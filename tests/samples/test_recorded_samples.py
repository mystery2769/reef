"""The policy sample of a report and its recorded calls (``SampleAssembly``)."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace

import pytest
from tests.support.conversations import conversation
from tests.support.job_data import FixedBatches
from tests.support.records import item_records

from reef.core.trajectory.atif import make_trajectory
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import SAMPLES_FILE, job_data_key, write_job_data_batches
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore


@pytest.mark.parametrize("multi_turn", [False, True])
def test_a_policy_report_trains_its_last_call_or_its_whole_trajectory(multi_turn: bool) -> None:
    first = conversation("call-1", 1)
    recorded = conversation("call-3", 3)
    last = replace(recorded, payload={**recorded.payload, "artifact_id": "a1"})
    scored = AgentRecord.create(
        agent_record_id="r1", scenario="math", request_type=RequestType.REPORT, payload={"references": ["call-3"]}
    )
    assembly = SampleAssembly(SampleAssemblySettings(accept_multi_turn_policy_samples=multi_turn))
    sample = assembly.build(ReportContext(scored, 1.0, (first, last)), 1.0)
    agent_steps = [step for step in sample.trajectory["steps"] if step["source"] == "agent"]
    # The last call alone resends the first reply as context; the whole trajectory trains both replies.
    assert [step.get("is_copied_context", False) for step in agent_steps] == [not multi_turn, False]
    assert sample.source_agent_record_ids == (("call-1", "call-3") if multi_turn else ("call-3",))
    assert sample.metadata["reward"] == 1.0 and sample.metadata["report_agent_record_id"] == "r1"
    assert sample.artifact_id == "a1"
    assert "tokens" not in sample.training


def test_a_policy_report_of_several_trajectories_requires_multi_turn_samples() -> None:
    first, second = conversation("call-a", 1), conversation("call-b", 1)
    scored = AgentRecord.create(
        agent_record_id="r1",
        scenario="math",
        request_type=RequestType.REPORT,
        payload={"references": ["call-a", "call-b"]},
    )
    assembly = SampleAssembly(SampleAssemblySettings())
    with pytest.raises(ValueError, match="several trajectories"):
        assembly.build(ReportContext(scored, 1.0, (first, second)), 1.0)


def test_a_recorded_tool_call_trains_with_the_key_order_that_the_model_wrote(tmp_path) -> None:
    payload = {
        "messages": [{"role": "user", "content": "go"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Write a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    },
                },
            }
        ],
        "response": {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    "arguments": '{"path":"a.py","content":"x = 1"}',
                                },
                            }
                        ],
                    }
                }
            ]
        },
    }
    record = AgentRecord.create(
        scenario="math", request_type=RequestType.INFERENCE, payload=payload, agent_record_id="write-1", created_at=1.0
    )
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    data_store = SQLiteDataStore(None, task_files)
    with closing(task_files), closing(data_store):
        records = item_records(data_store, "math", "acme")
        records.append(record)
        stored = records.read("math", "write-1")
        assert stored is not None
        sample = make_trajectory((stored,))
        data_store.create("acme", [NewItem("write-1", dict(sample.trajectory), {"kind": "trajectory"})])
        held = data_store.read("acme", "write-1")
        assert held is not None and held.content is not None
        trained_sample = TrajectorySample(held.content)
        written = write_job_data_batches(FixedBatches(((trained_sample,),)), tmp_path / "job", workers=1)
        line = json.loads((tmp_path / "job" / SAMPLES_FILE).read_text().splitlines()[0])
        trained = line["trajectory"]
        function = trained["agent"]["tool_definitions"][0]["function"]
        assert list(function) == ["name", "description", "parameters"]
        assert list(function["parameters"]["properties"]) == ["path", "content"]
        assert list(trained["steps"][-1]["tool_calls"][0]["arguments"]) == ["path", "content"]
        assert written.key == job_data_key(JobData("job", (trained_sample,)))
