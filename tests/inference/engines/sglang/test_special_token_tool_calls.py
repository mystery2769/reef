"""SGLang tool calls whose marker is a special token, such as Mistral's ``[TOOL_CALLS]``."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from reef_client.provider_protocol import stream_events

from reef.inference.engines.sglang.chat import SGLangGenerateClient, SGLangInferenceHandler
from reef.inference.types import InferenceArtifact

CALL = '[{"name": "get_weather", "arguments": {"city": "Paris"}}]'
MARKER_ID = 2
EOS_ID = 1
PROMPT_IDS = [10, 11]


class MarkerTokenizer:
    """A tokenizer that treats ``[TOOL_CALLS]`` and ``</s>`` as special tokens."""

    eos_token_id = EOS_ID

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        del messages, kwargs
        assert tokenize is True and add_generation_prompt is True
        return list(PROMPT_IDS)

    def encode_reply(self) -> list[int]:
        return [MARKER_ID, *[ord(character) for character in CALL], EOS_ID]

    def decode(self, token_ids, *, skip_special_tokens=False):
        pieces = []
        for token_id in token_ids:
            if token_id == MARKER_ID:
                if not skip_special_tokens:
                    pieces.append("[TOOL_CALLS]")
            elif token_id == EOS_ID:
                if not skip_special_tokens:
                    pieces.append("</s>")
            else:
                pieces.append(chr(token_id))
        return "".join(pieces)


class MarkerParser:
    """Looks for ``[TOOL_CALLS]`` in the decoded text, as SGLang's Mistral detector does."""

    def has_tool_call(self, text):
        return "[TOOL_CALLS]" in text

    def parse_non_stream(self, text):
        before, calls = text.split("[TOOL_CALLS]", 1)
        parsed = json.loads(calls)
        return before, [
            SimpleNamespace(name=call["name"], parameters=json.dumps(call["arguments"])) for call in parsed
        ]


class MarkerClient(SGLangGenerateClient):
    def tool_parser(self, tools, parser_name, tokenizer):
        del tools, parser_name, tokenizer
        return MarkerParser()


def tool_request(**overrides):
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
    }
    body.update(overrides)
    return body


async def serve_sglang(tokenizer: MarkerTokenizer, run):
    received = []

    async def generate(request):
        payload = await request.json()
        received.append(payload)
        skip = payload["sampling_params"].get("skip_special_tokens", True)
        ids = tokenizer.encode_reply()
        text = tokenizer.decode(ids[:-1], skip_special_tokens=skip)
        answer = {
            "text": text,
            "output_ids": ids,
            "meta_info": {"finish_reason": {"type": "stop", "matched": EOS_ID}, "completion_tokens": len(ids)},
        }
        if not payload["stream"]:
            return web.json_response(answer)
        return web.Response(
            text=f"data: {json.dumps(answer)}\n\ndata: [DONE]\n\n",
            content_type="text/event-stream",
        )

    app = web.Application()
    app.router.add_post("/generate", generate)
    server = TestServer(app)
    await server.start_server()
    try:
        return await run(str(server.make_url("")).rstrip("/"), received)
    finally:
        await server.close()


async def buffered_and_streamed(handler, payload):
    artifact = InferenceArtifact("a")
    message = (await handler.inference(artifact, "/v1/chat/completions", dict(payload)))["choices"][0]["message"]
    stream = await handler.inference_stream(artifact, "/v1/chat/completions", {**payload, "stream": True})
    sent = b"".join([chunk async for chunk in stream.chunks])
    deltas = [event["choices"][0]["delta"] for event in stream_events([sent]) if event.get("choices")]
    streamed = {
        "content": "".join(delta.get("content") or "" for delta in deltas),
        "tool_calls": [call for delta in deltas for call in delta.get("tool_calls") or []],
    }
    return message, streamed


def tool_names(message) -> list[str]:
    return [call["function"]["name"] for call in message.get("tool_calls") or []]


@pytest.mark.unit
def test_sglang_keeps_a_special_tool_marker_on_buffered_and_streamed_calls() -> None:
    tokenizer = MarkerTokenizer()

    async def run(base_url, received):
        handler = SGLangInferenceHandler(
            base_url,
            model_path="m",
            tokenizer=tokenizer,
            tool_call_parser="mistral",
            client=MarkerClient(),
        )
        message, streamed = await buffered_and_streamed(handler, tool_request())
        assert received[0]["sampling_params"]["skip_special_tokens"] is False
        assert received[1]["sampling_params"]["skip_special_tokens"] is False
        return message, streamed

    message, streamed = asyncio.run(serve_sglang(tokenizer, run))
    for got in (message, streamed):
        assert tool_names(got) == ["get_weather"]
        assert not got.get("content")


@pytest.mark.unit
@pytest.mark.parametrize(
    "payload",
    [
        {"model": "m", "messages": [{"role": "user", "content": "Weather in Paris?"}]},
        tool_request(tool_choice="none"),
    ],
    ids=["no-tools", "tool-choice-none"],
)
def test_sglang_leaves_skip_special_tokens_unset_when_no_tool_parser_runs(payload) -> None:
    tokenizer = MarkerTokenizer()

    async def run(base_url, received):
        handler = SGLangInferenceHandler(
            base_url,
            model_path="m",
            tokenizer=tokenizer,
            tool_call_parser="mistral",
            client=MarkerClient(),
        )
        await handler.inference(InferenceArtifact("a"), "/v1/chat/completions", dict(payload))
        return received[0]["sampling_params"]

    sampling = asyncio.run(serve_sglang(tokenizer, run))
    assert "skip_special_tokens" not in sampling


@pytest.mark.unit
@pytest.mark.parametrize("skip_special_tokens", [True, False])
def test_sglang_forwards_an_explicit_skip_special_tokens_value(skip_special_tokens) -> None:
    tokenizer = MarkerTokenizer()

    async def run(base_url, received):
        handler = SGLangInferenceHandler(
            base_url,
            model_path="m",
            tokenizer=tokenizer,
            tool_call_parser="mistral",
            client=MarkerClient(),
        )
        payload = tool_request(skip_special_tokens=skip_special_tokens)
        message = (await handler.inference(InferenceArtifact("a"), "/v1/chat/completions", payload))["choices"][0][
            "message"
        ]
        return received[0]["sampling_params"]["skip_special_tokens"], message

    forwarded, message = asyncio.run(serve_sglang(tokenizer, run))
    assert forwarded is skip_special_tokens
    if skip_special_tokens:
        assert tool_names(message) == []
        assert message["content"] == CALL
    else:
        assert tool_names(message) == ["get_weather"]
        assert not message.get("content")


@pytest.mark.unit
def test_sglang_sampling_params_keep_client_and_extra_skip_special_tokens() -> None:
    client = SGLangGenerateClient()
    tools = tool_request()
    assert client.sampling_params(tools, {})["skip_special_tokens"] is False
    assert client.sampling_params({**tools, "skip_special_tokens": True}, {})["skip_special_tokens"] is True
    extra = client.sampling_params({**tools, "sglang_sampling_params": {"skip_special_tokens": True}}, {})
    assert extra["skip_special_tokens"] is True
    defaults = client.sampling_params(tools, {"skip_special_tokens": True})
    assert defaults["skip_special_tokens"] is False
