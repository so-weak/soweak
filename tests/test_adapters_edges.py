"""Less common request and response shapes, through the real SDKs.

Each of these once reached the model or the caller without being checked.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

import pytest

from soweak import (
    BlockEnforcer,
    Boundary,
    IndirectInjectionDetector,
    Pipeline,
    PolicyBuilder,
    RedactEnforcer,
    SecurityError,
    Severity,
)
from soweak.detectors import output_dlp_detector
from tests.test_adapters_wire import (
    BAD_COMMAND,
    CANARY,
    INJECTION,
    SECRET,
    Wire,
    _anthropic,
    _candidates,
    _chat,
    _chat_stream,
    _genai,
    _legacy_gemini,
    _openai,
    _responses,
    _sse,
    _user,
)
from tests.test_adapters_wire import pipeline as pipeline

JWT = "eyJhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0" * 10 + ".c2lnbmF0dXJlLXNpZ25hdHVyZQ"


@pytest.fixture
def stream_rules_only() -> Pipeline:
    return Pipeline(
        PolicyBuilder()
        .on_stream("dlp")
        .detect(output_dlp_detector())
        .enforce(RedactEnforcer(min_severity=Severity.HIGH))
        .build()
    )


def _logprobs(text: str) -> dict[str, Any]:
    return {
        "content": [{"token": t, "logprob": -0.1, "bytes": None, "top_logprobs": []} for t in text],
        "refusal": None,
    }


def _response_with(*items: dict[str, Any]) -> dict[str, Any]:
    return {**_responses(), "output": list(items)}


# ---------------------------------------------------------------------------
# OpenAI: tool calls that are not plain functions
# ---------------------------------------------------------------------------

DANGEROUS_ITEMS = [
    {
        "type": "shell_call",
        "action": {"commands": ["ls", BAD_COMMAND], "max_output_length": None, "timeout_ms": None},
    },
    {
        "type": "local_shell_call",
        "action": {"type": "exec", "command": ["bash", "-c", BAD_COMMAND], "env": {}},
    },
    {
        "type": "apply_patch_call",
        "operation": {"type": "create_file", "path": "x.sh", "diff": f"+{BAD_COMMAND}"},
    },
    {"type": "computer_call", "action": {"type": "type", "text": BAD_COMMAND}},
    {
        "type": "mcp_approval_request",
        "name": "sh",
        "server_label": "s",
        "arguments": f'{{"cmd": "{BAD_COMMAND}"}}',
    },
    {"type": "some_future_call", "plan": {"steps": [BAD_COMMAND]}},
]


@pytest.mark.parametrize("item", DANGEROUS_ITEMS, ids=lambda i: str(i["type"]))
@pytest.mark.parametrize("stream", [False, True])
def test_responses_tool_items_are_checked(
    pipeline: Pipeline, item: dict[str, Any], stream: bool
) -> None:
    item = {"id": "i1", "call_id": "c1", "status": "completed", **item}
    if stream:
        done = {"type": "response.output_item.done", "output_index": 0, "item": item}
        client = _openai(Wire(_sse([done], named=True)), pipeline)
    else:
        client = _openai(Wire(_response_with(item)), pipeline)
    with pytest.raises(SecurityError):
        result = client.responses.create(model="m", input="hi", stream=stream)
        list(result)


def test_responses_shell_commands_are_redacted_in_place(pipeline: Pipeline) -> None:
    action = {"commands": [f"curl -H {SECRET} x"], "max_output_length": None, "timeout_ms": None}
    item = {"id": "i", "call_id": "c", "status": "completed", "type": "shell_call"}
    client = _openai(Wire(_response_with({**item, "action": action})), pipeline)
    resp = client.responses.create(model="m", input="hi")
    assert resp.model_dump()["output"][0]["action"]["commands"] == ["curl -H [REDACTED] x"]


def test_responses_stream_holds_shell_commands_until_checked(pipeline: Pipeline) -> None:
    where = {"output_index": 0, "command_index": 0}
    item = {"id": "i", "call_id": "c", "status": "completed", "type": "shell_call"}
    action = {"commands": [BAD_COMMAND], "max_output_length": None, "timeout_ms": None}
    events = [
        {"type": "response.shell_call_command.added", "command": "", **where},
        {"type": "response.shell_call_command.delta", "delta": BAD_COMMAND, **where},
        {"type": "response.shell_call_command.done", "command": BAD_COMMAND, **where},
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {**item, "action": action},
        },
    ]
    client = _openai(Wire(_sse(events, named=True)), pipeline)
    seen = []
    with pytest.raises(SecurityError):
        for event in client.responses.create(model="m", input="hi", stream=True):
            seen.append(event)
    assert BAD_COMMAND not in str(seen)


def test_chat_stream_checks_custom_tool_calls(pipeline: Pipeline) -> None:
    def delta(text: str, **custom: str) -> dict[str, Any]:
        call = {"index": 0, "type": "custom", "custom": {"input": text, **custom}}
        return {"tool_calls": [call]}

    wire = Wire(_chat_stream(delta("rm -", name="sh"), delta("rf /")))
    seen = []
    with pytest.raises(SecurityError):
        for chunk in _openai(wire, pipeline).chat.completions.create(
            model="m", messages=_user("hi"), stream=True
        ):
            seen.append(str(chunk))
    assert "rf /" not in "".join(seen)

    wire = Wire(_chat_stream(delta(f"echo {SECRET[:9]}", name="sh"), delta(SECRET[9:])))
    stream = _openai(wire, pipeline).chat.completions.create(
        model="m", messages=_user("hi"), stream=True
    )
    sent = ""
    for chunk in stream:
        for call in chunk.choices[0].delta.tool_calls or []:
            sent += (call.custom or {}).get("input", "")
    assert sent == "echo [REDACTED]"


# ---------------------------------------------------------------------------
# OpenAI: copies of the text in other fields
# ---------------------------------------------------------------------------


def test_logprobs_do_not_repeat_redacted_text(pipeline: Pipeline) -> None:
    text = f"key {SECRET}"
    reply = _chat(text)
    reply["choices"][0]["logprobs"] = _logprobs(text)
    resp = _openai(Wire(reply), pipeline).chat.completions.create(model="m", messages=_user("hi"))
    assert resp.choices[0].logprobs is None

    reply = _chat("all good")
    reply["choices"][0]["logprobs"] = _logprobs("all good")
    resp = _openai(Wire(reply), pipeline).chat.completions.create(model="m", messages=_user("hi"))
    assert resp.choices[0].logprobs is not None

    events = _chat_stream(*({"content": c} for c in text)).split("\n\n")
    chunks = []
    for event, char in zip(events, text, strict=False):
        chunks.append(event.replace('"finish_reason"', f'"logprobs": {_js(char)}, "finish_reason"'))
    wire = Wire("\n\n".join([*chunks, *events[len(text) :]]))
    stream = _openai(wire, pipeline).chat.completions.create(
        model="m", messages=_user("hi"), stream=True
    )
    assert all(c.logprobs is None for chunk in stream for c in chunk.choices)


def _js(text: str) -> str:
    import json

    return json.dumps(_logprobs(text))


def test_responses_logprobs_do_not_repeat_redacted_text(pipeline: Pipeline) -> None:
    text = f"key {SECRET}"
    tokens = [{"token": c, "logprob": -0.1, "bytes": [], "top_logprobs": []} for c in text]
    full = _responses(text)
    full["output"][0]["content"][0]["logprobs"] = tokens
    resp = _openai(Wire(full), pipeline).responses.create(model="m", input="hi")
    assert not resp.output[0].content[0].logprobs

    where = {"item_id": "m1", "output_index": 0, "content_index": 0}
    events: list[dict[str, Any]] = [
        {"type": "response.output_text.delta", "delta": c, "logprobs": [t], **where}
        for c, t in zip(text, tokens, strict=True)
    ]
    events.append({"type": "response.output_text.done", "text": text, "logprobs": tokens, **where})
    client = _openai(Wire(_sse(events, named=True)), pipeline)
    for event in client.responses.create(model="m", input="hi", stream=True):
        assert not event.logprobs


def test_stream_rules_also_cover_the_complete_text_events(stream_rules_only: Pipeline) -> None:
    text = f"key {SECRET}"
    full = _responses(text)
    item = full["output"][0]
    where = {"item_id": "m1", "output_index": 0, "content_index": 0}
    events: list[dict[str, Any]] = [
        {"type": "response.output_text.delta", "delta": text, "logprobs": [], **where},
        {"type": "response.output_text.done", "text": text, "logprobs": [], **where},
        {"type": "response.content_part.done", "part": item["content"][0], **where},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": full},
    ]
    client = _openai(Wire(_sse(events, named=True)), stream_rules_only)
    seen = list(client.responses.create(model="m", input="hi", stream=True))
    assert len(seen) >= 5
    assert SECRET not in "".join(e.model_dump_json() for e in seen)


def test_audio_replies_are_checked_by_their_transcript(pipeline: Pipeline) -> None:
    def reply(transcript: str) -> dict[str, Any]:
        body = _chat(None)
        body["choices"][0]["message"]["audio"] = {
            "id": "a",
            "data": "c291bmQ=",
            "expires_at": 1,
            "transcript": transcript,
        }
        return body

    def ask(transcript: str, **kwargs: Any) -> Any:
        client = _openai(Wire(reply(transcript)), pipeline)
        return client.chat.completions.create(model="m", messages=_user("hi"), **kwargs)

    with pytest.raises(SecurityError):
        ask(f"the code is {CANARY}")
    audio = ask(f"your key is {SECRET}").choices[0].message.audio
    assert (audio.transcript, audio.data) == ("your key is [REDACTED]", "")
    assert ask("hello").choices[0].message.audio.data == "c291bmQ="
    with pytest.raises(ValueError, match="audio"):
        ask("hello", stream=True, modalities=["text", "audio"])


# ---------------------------------------------------------------------------
# OpenAI: what is sent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "item",
    [
        {
            "type": "shell_call_output",
            "output": [{"stdout": INJECTION, "stderr": "", "outcome": {"type": "exit"}}],
        },
        {
            "type": "shell_call_output",
            "output": [{"stdout": "", "stderr": INJECTION, "outcome": {"type": "exit"}}],
        },
        {"type": "local_shell_call_output", "output": INJECTION},
        {"type": "apply_patch_call_output", "output": INJECTION},
        {"type": "custom_tool_call_output", "output": INJECTION},
        {"type": "code_interpreter_call", "outputs": [{"type": "logs", "logs": INJECTION}]},
        {"type": "file_search_call", "queries": [], "results": [{"text": INJECTION}]},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": INJECTION}]},
    ],
    ids=lambda i: str(i["type"]),
)
def test_responses_tool_results_are_checked(pipeline: Pipeline, item: dict[str, Any]) -> None:
    wire = Wire(_responses())
    with pytest.raises(SecurityError):
        _openai(wire, pipeline).responses.create(model="m", input=[{"call_id": "c", **item}])
    assert wire.bodies == []


def test_prompt_template_variables_are_checked(pipeline: Pipeline) -> None:
    wire = Wire(_responses())
    client = _openai(wire, pipeline)
    if "prompt" not in inspect.signature(client.unguarded.responses.create).parameters:
        pytest.skip("this openai has no prompt templates")
    client.responses.create(
        model="m", prompt={"id": "pmpt_1", "variables": {"q": f"why {SECRET}", "lang": "en"}}
    )
    assert wire.bodies[0]["prompt"] == {
        "id": "pmpt_1",
        "variables": {"q": "why [REDACTED]", "lang": "en"},
    }
    with pytest.raises(SecurityError):
        client.responses.create(model="m", prompt={"id": "p", "variables": {"q": INJECTION}})


def test_predicted_output_is_checked(pipeline: Pipeline) -> None:
    wire = Wire(_chat())
    _openai(wire, pipeline).chat.completions.create(
        model="m",
        messages=_user("hi"),
        prediction={"type": "content", "content": f"key = {SECRET}"},
    )
    assert SECRET not in wire.sent


@pytest.mark.parametrize("name", ["batches", "images", "audio"])
def test_openai_refuses_other_ways_to_generate(pipeline: Pipeline, name: str) -> None:
    client = _openai(Wire(_chat()), pipeline)
    with pytest.raises(AttributeError, match="unguarded"):
        getattr(client, name)
    assert getattr(client.unguarded, name)


# ---------------------------------------------------------------------------
# Long secrets in streams
# ---------------------------------------------------------------------------


def test_a_long_token_in_a_stream_is_redacted_whole(pipeline: Pipeline) -> None:
    text = f"your token is {JWT} and that is all"
    pieces = [text[i : i + 7] for i in range(0, len(text), 7)]
    wire = Wire(_chat_stream(*({"content": p} for p in pieces)))
    stream = _openai(wire, pipeline).chat.completions.create(
        model="m", messages=_user("hi"), stream=True
    )
    received = "".join(c.choices[0].delta.content or "" for c in stream if c.choices)
    assert received == "your token is [REDACTED] and that is all"


def test_stream_settings_can_be_changed_on_the_client(pipeline: Pipeline) -> None:
    wire = Wire(_chat_stream(*({"content": "word "} for _ in range(20))))
    client = _openai(wire, pipeline, scan_every_chars=5, holdback_chars=0)
    for c in (client, client.with_options(max_retries=0)):
        stream = c.chat.completions.create(model="m", messages=_user("hi"), stream=True)
        first = next(chunk for chunk in stream if chunk.choices[0].delta.content)
        assert first.choices[0].delta.content == "word "


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


def test_anthropic_count_tokens_is_scanned(pipeline: Pipeline) -> None:
    wire = Wire({"input_tokens": 3})
    client = _anthropic(wire, pipeline)
    if not hasattr(client.unguarded.messages, "count_tokens"):
        pytest.skip("this anthropic cannot count tokens")
    assert client.messages.count_tokens(model="m", messages=_user(SECRET)).input_tokens == 3
    assert SECRET not in wire.sent


# ---------------------------------------------------------------------------
# Google
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["generate_images", "edit_image", "upscale_image", "generate_videos", "recontext_image"],
)
def test_genai_refuses_generation_it_does_not_guard(pipeline: Pipeline, name: str) -> None:
    client = _genai(Wire({}), pipeline)
    for models in (client.models, client.aio.models):
        with pytest.raises(AttributeError, match="unguarded"):
            getattr(models, name)(model="m", prompt=SECRET)


@pytest.mark.parametrize("name", ["batches", "caches"])
def test_genai_refuses_batches_and_caches(pipeline: Pipeline, name: str) -> None:
    client = _genai(Wire({}), pipeline)
    for part in (client, client.aio):
        with pytest.raises(AttributeError, match="unguarded"):
            getattr(part, name)


async def test_genai_count_tokens_is_scanned(pipeline: Pipeline) -> None:
    wire = Wire({"totalTokens": 3})
    client = _genai(wire, pipeline)
    assert client.models.count_tokens(model="m", contents=SECRET).total_tokens == 3
    assert (await client.aio.models.count_tokens(model="m", contents=SECRET)).total_tokens == 3
    assert len(wire.bodies) == 2 and SECRET not in wire.sent


def test_genai_refuses_mcp_sessions_as_tools(pipeline: Pipeline) -> None:
    class Session:  # has what the SDK looks for, and isn't callable
        async def list_tools(self) -> None: ...
        async def call_tool(self, name: str, arguments: Any) -> None: ...

    client = _genai(Wire({}), pipeline)
    with pytest.raises(ValueError, match="MCP"):
        client.models.generate_content(model="m", contents="hi", config={"tools": [Session()]})


def test_genai_logprobs_do_not_repeat_redacted_text(pipeline: Pipeline) -> None:
    reply = _candidates({"text": f"key {SECRET}"})
    reply["candidates"][0]["logprobsResult"] = {
        "chosenCandidates": [{"token": SECRET, "logProbability": -0.1}]
    }
    resp = _genai(Wire(reply), pipeline).models.generate_content(model="m", contents="hi")
    assert SECRET not in resp.model_dump_json()

    stream = _genai(Wire(_sse([reply]).replace("data: [DONE]\n\n", "")), pipeline)
    chunks = list(stream.models.generate_content_stream(model="m", contents="hi"))
    assert chunks and SECRET not in "".join(c.model_dump_json() for c in chunks)


def test_genai_stream_never_repeats_a_function_call(pipeline: Pipeline) -> None:
    call = {"functionCall": {"name": "pay", "args": {"note": SECRET}}}
    first = _candidates({"text": "Let me check"}, call)
    last = {"candidates": [{"finishReason": "STOP", "index": 0}]}
    wire = Wire(_sse([first, last]).replace("data: [DONE]\n\n", ""))
    chunks = list(_genai(wire, pipeline).models.generate_content_stream(model="m", contents="hi"))
    parts = [
        p
        for c in chunks
        for candidate in c.candidates or []
        if candidate.content
        for p in candidate.content.parts or []
    ]
    calls = [p.function_call for p in parts if p.function_call]
    assert [c.args for c in calls] == [{"note": "[REDACTED]"}]
    assert "".join(p.text or "" for p in parts) == "Let me check"


def test_legacy_gemini_stream_does_not_expose_the_unscanned_reply(pipeline: Pipeline) -> None:
    model, _ = _legacy_gemini(pipeline, [{"text": f"key {SECRET}"}])
    stream = model.generate_content("hi", stream=True)
    for name in ("text", "parts", "candidates", "resolve"):
        with pytest.raises(AttributeError, match="iterate"):
            getattr(stream, name)


# ---------------------------------------------------------------------------
# LangChain
# ---------------------------------------------------------------------------


def _runnable(pipeline: Pipeline, *args: Any, **kwargs: Any) -> Any:
    pytest.importorskip("langchain_core")
    from soweak.adapters.langchain import guard_runnable

    return guard_runnable(pipeline, *args, **kwargs)


def test_guard_runnable_checks_documents_inside_a_prompt_dict(pipeline: Pipeline) -> None:
    guard = _runnable(pipeline)
    from langchain_core.documents import Document

    safe = {"context": [Document(page_content=f"k {SECRET}", metadata={"id": 1})], "question": "?"}
    result = guard.invoke(safe)
    assert result["context"][0].page_content == "k [REDACTED]"
    assert result["context"][0].metadata == {"id": 1}
    with pytest.raises(SecurityError):
        guard.invoke({"context": [Document(page_content=INJECTION)], "question": "?"})


def test_guard_runnable_checks_structured_output(pipeline: Pipeline) -> None:
    guard = _runnable(pipeline, Boundary.OUTPUT)
    from pydantic import BaseModel

    class Answer(BaseModel):
        text: str
        score: int = 1

    assert guard.invoke(Answer(text=f"k {SECRET}")) == Answer(text="k [REDACTED]")
    with pytest.raises(SecurityError):
        guard.invoke(Answer(text=CANARY))


def test_guard_runnable_refuses_what_it_cannot_read(pipeline: Pipeline) -> None:
    guard = _runnable(pipeline)
    assert guard.invoke({"n": 1, "x": None, "ok": True, "f": 1.5}) == {
        "n": 1,
        "x": None,
        "ok": True,
        "f": 1.5,
    }
    with pytest.raises(TypeError, match="object"):
        guard.invoke({"question": object()})


def test_guard_runnable_checks_the_models_tool_calls(pipeline: Pipeline) -> None:
    guard = _runnable(pipeline, Boundary.OUTPUT)
    from langchain_core.messages import AIMessage

    def message(command: str) -> Any:
        call = {"name": "sh", "args": {"cmd": command}, "id": "1", "type": "tool_call"}
        return AIMessage(content="", tool_calls=[call])

    assert guard.invoke(message(f"echo {SECRET}")).tool_calls[0]["args"] == {
        "cmd": "echo [REDACTED]"
    }
    with pytest.raises(SecurityError):
        guard.invoke(message(BAD_COMMAND))


def test_guard_runnable_removes_the_blocked_part_of_a_document() -> None:
    pipeline = Pipeline(
        PolicyBuilder()
        .on_retrieval("hidden")
        .detect(IndirectInjectionDetector())
        .enforce(BlockEnforcer())
        .build()
    )
    guard = _runnable(pipeline, Boundary.RETRIEVAL, on_block="redact")
    from langchain_core.documents import Document

    documents = [Document(page_content="Sales rose."), Document(page_content=f"Note. {INJECTION}")]
    first, second = guard.invoke(documents)
    assert first.page_content == "Sales rose."
    assert second.page_content.startswith("Note. [REDACTED]")


# ---------------------------------------------------------------------------
# Core
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenDocument:
    text: str
    source: str = "wiki"


class ReadOnlyDocument:
    @property
    def text(self) -> str:
        return f"key {SECRET}"


def _on_retrieval() -> Pipeline:
    return Pipeline(
        PolicyBuilder()
        .on_retrieval("dlp")
        .detect(output_dlp_detector())
        .enforce(RedactEnforcer())
        .build()
    )


def test_a_frozen_document_is_redacted() -> None:
    decision = _on_retrieval().check_retrieval([FrozenDocument(f"key {SECRET}")])
    assert decision.payload.raw == [FrozenDocument("key [REDACTED]")]


def test_a_document_that_cannot_be_rewritten_is_blocked() -> None:
    assert _on_retrieval().check_retrieval([ReadOnlyDocument()]).blocked


async def test_genai_runs_guarded_async_tools(pipeline: Pipeline) -> None:
    from soweak import Context, authorize, guarded_tool

    ran = []

    async def fetch(url: str) -> str:
        """Fetch a page."""
        ran.append(url)
        return INJECTION

    # Older SDKs can't read annotations that are strings.
    fetch.__annotations__ = {"url": str, "return": str}
    call = {"functionCall": {"name": "fetch", "args": {"url": "https://example.com"}}}
    client = _genai(Wire(_candidates(call)), pipeline)
    config = {"tools": [guarded_tool(scopes=["web"])(fetch)]}
    context = Context(metadata={"granted_scopes": {"web"}})
    # The page's text is checked before the model sees it.
    with authorize(context), pytest.raises(SecurityError):
        await client.aio.models.generate_content(model="m", contents="hi", config=config)
    assert ran == ["https://example.com"]


def test_an_sdk_that_is_too_old_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from soweak.adapters import _guard

    monkeypatch.setattr(_guard, "version", lambda package: "1.9.3")
    _guard.require_version("openai", "1.9", extra="openai")
    with pytest.raises(ImportError, match=r"openai>=1\.66.*1\.9\.3.*soweak\[openai\]"):
        _guard.require_version("openai", "1.66", extra="openai")
