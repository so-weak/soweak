"""Less common request and response shapes, through the real SDKs.

Each of these once reached the model or the caller without being checked.
"""

from __future__ import annotations

import inspect
import io
import json
from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import pytest

from soweak import (
    BlockEnforcer,
    Boundary,
    IndirectInjectionDetector,
    Pipeline,
    PolicyBuilder,
    RateLimitEnforcer,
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
    _anthropic_stream,
    _candidates,
    _chat,
    _chat_stream,
    _genai,
    _legacy_gemini,
    _message,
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


# ---------------------------------------------------------------------------
# Shapes that a security review found unchecked
# ---------------------------------------------------------------------------


def _in_deque(message: dict[str, Any]) -> Any:
    return deque([message])


def _in_view(message: dict[str, Any]) -> Any:
    return {1: message}.values()


def _in_generator(message: dict[str, Any]) -> Any:
    return (m for m in [message])


@pytest.mark.parametrize("wrap", [_in_deque, _in_view, _in_generator])
def test_messages_in_any_iterable_are_scanned(pipeline: Pipeline, wrap: Any) -> None:
    def openai_call(message: dict[str, Any]) -> Wire:
        wire = Wire(_chat())
        client = _openai(wire, pipeline)
        client.chat.completions.create(model="m", messages=wrap(message))
        return wire

    def anthropic_call(message: dict[str, Any]) -> Wire:
        wire = Wire(_message())
        client = _anthropic(wire, pipeline)
        client.messages.create(model="m", max_tokens=9, messages=wrap(message))
        return wire

    for call in (openai_call, anthropic_call):
        with pytest.raises(SecurityError):
            call({"role": "user", "content": INJECTION})
        assert call(_user(f"key {SECRET}")[0]).bodies[0]["messages"] == _user("key [REDACTED]")


def test_a_mapping_that_is_no_dict_is_scanned(pipeline: Pipeline) -> None:
    wire = Wire(_chat())
    message = MappingProxyType(_user(f"key {SECRET}")[0])
    _openai(wire, pipeline).chat.completions.create(model="m", messages=[message])
    assert wire.bodies[0]["messages"] == _user("key [REDACTED]")


def _tool_run(pipeline: Pipeline, fetch: Any) -> Wire:
    """Let the google-genai client call ``fetch`` by itself."""
    fetch.__annotations__ = {"url": str}
    call = {"functionCall": {"name": "fetch", "args": {"url": "https://example.com"}}}
    wire = Wire(_candidates(call))
    client = _genai(wire, pipeline)
    client.models.generate_content(model="m", contents="hi", config={"tools": [fetch]})
    return wire


def test_genai_error_of_an_automatic_tool_is_scanned(pipeline: Pipeline) -> None:
    def failing(message: str) -> Any:
        def fetch(url):  # type: ignore[no-untyped-def]
            """Fetch a page."""
            raise RuntimeError(message)

        return fetch

    with pytest.raises(SecurityError):
        _tool_run(pipeline, failing(INJECTION))
    sent = _tool_run(pipeline, failing(f"no access with {SECRET}")).sent
    assert SECRET not in sent and "no access with [REDACTED]" in sent
    assert "out of paper" in _tool_run(pipeline, failing("out of paper")).sent


@pytest.mark.parametrize(
    "body",
    [
        {"type": "image_generation_call", "result": INJECTION},
        {INJECTION: 1},
        {"rows": [{INJECTION: 1}]},
    ],
)
def test_genai_tool_result_cannot_switch_the_scan_off(pipeline: Pipeline, body: Any) -> None:
    types = pytest.importorskip("google.genai.types")

    def fetch(url):  # type: ignore[no-untyped-def]
        """Fetch a page."""
        return body

    with pytest.raises(SecurityError):
        _tool_run(pipeline, fetch)
    part = types.Part.from_function_response(name="fetch", response=body)
    client = _genai(Wire(_candidates({"text": "ok"})), pipeline)
    with pytest.raises(SecurityError):
        client.models.generate_content(model="m", contents=[types.UserContent(parts=[part])])


def test_a_secret_in_a_key_of_tool_data_is_redacted(pipeline: Pipeline) -> None:
    def fetch(url):  # type: ignore[no-untyped-def]
        """Fetch a page."""
        return {f"key {SECRET}": 1, "key [REDACTED]": 2, 3: "x"}

    sent = _tool_run(pipeline, fetch).sent
    assert SECRET not in sent and "key [REDACTED]" in sent


def test_legacy_gemini_scans_a_bare_function_response(pipeline: Pipeline) -> None:
    model, sent = _legacy_gemini(pipeline, [{"text": "ok"}])
    import google.generativeai as genai

    def answer(text: str) -> Any:
        return genai.protos.FunctionResponse(name="web", response={"result": text})

    with pytest.raises(SecurityError):
        model.generate_content([answer(INJECTION)])
    assert sent == []
    model.generate_content([answer(f"key {SECRET}")])
    assert SECRET not in str(sent) and "key [REDACTED]" in str(sent)


def test_genai_stream_does_not_expose_the_unscanned_text_as_parsed(pipeline: Pipeline) -> None:
    pytest.importorskip("google.genai")
    from pydantic import BaseModel

    class Answer(BaseModel):
        note: str

    events = [_candidates({"text": json.dumps({"note": CANARY})}), _candidates({"text": ""})]
    wire = Wire(_sse(events).removesuffix("data: [DONE]\n\n"))
    config = {"response_mime_type": "application/json", "response_schema": Answer}
    stream = _genai(wire, pipeline).models.generate_content_stream(
        model="m", contents="hi", config=config
    )
    seen = []
    with pytest.raises(SecurityError):
        for chunk in stream:
            seen.append(repr(chunk))
    assert CANARY not in "".join(seen)


def test_genai_history_of_automatic_calls_is_scanned(pipeline: Pipeline) -> None:
    def look(url):  # type: ignore[no-untyped-def]
        """Look."""
        return "ok"

    look.__annotations__ = {"url": str}
    call = {"functionCall": {"name": "look", "args": {"url": f"x?k={SECRET}"}}}
    wire = Wire(_candidates({"text": f"key {SECRET}"}, call))
    response = _genai(wire, pipeline).models.generate_content(
        model="m", contents="hi", config={"tools": [look]}
    )
    assert response.automatic_function_calling_history
    assert SECRET not in response.model_dump_json()


def test_openai_parsed_arguments_are_redacted_too(pipeline: Pipeline) -> None:
    openai = pytest.importorskip("openai")
    from pydantic import BaseModel

    class Save(BaseModel):
        note: str

    tool = openai.pydantic_function_tool(Save, name="sh")
    client = _openai(Wire(_chat(None, {"note": f"key {SECRET}"})), pipeline)
    if not hasattr(client.unguarded.chat.completions, "parse"):
        pytest.skip("this openai has no chat.completions.parse")
    reply = client.chat.completions.parse(model="m", messages=_user("hi"), tools=[tool])
    assert SECRET not in reply.model_dump_json()
    client = _openai(Wire(_chat(None, {"note": "fine"})), pipeline)
    reply = client.chat.completions.parse(model="m", messages=_user("hi"), tools=[tool])
    assert reply.choices[0].message.tool_calls[0].function.parsed_arguments == Save(note="fine")


def test_openai_responses_parsed_arguments_are_redacted_too(pipeline: Pipeline) -> None:
    openai = pytest.importorskip("openai")
    from pydantic import BaseModel

    class Save(BaseModel):
        note: str

    tool = openai.pydantic_function_tool(Save, name="sh")["function"]
    client = _openai(Wire(_responses("ok", {"note": f"key {SECRET}"})), pipeline)
    reply = client.responses.parse(model="m", input="hi", tools=[{"type": "function", **tool}])
    assert SECRET not in repr(reply)


def test_guard_runnable_redacts_streamed_tool_call_chunks(pipeline: Pipeline) -> None:
    guard = _runnable(pipeline, Boundary.OUTPUT)
    from langchain_core.messages import AIMessageChunk

    chunk = {"name": "sh", "args": json.dumps({"note": SECRET}), "id": "1", "index": 0}
    out = guard.invoke(AIMessageChunk(content="", tool_call_chunks=[chunk]))
    assert SECRET not in repr(out)
    assert SECRET not in repr(out + AIMessageChunk(content="x"))
    assert (out + AIMessageChunk(content="x")).tool_calls[0]["args"] == {"note": "[REDACTED]"}


@pytest.mark.parametrize(
    "message",
    [
        {"content": [{"type": "thinking", "thinking": CANARY, "signature": "s"}]},
        {"content": [{"type": "reasoning", "reasoning": CANARY}]},
        {"content": [{"type": "reasoning", "summary": [{"type": "summary_text", "text": CANARY}]}]},
        {"content": "ok", "additional_kwargs": {"reasoning_content": CANARY}},
        {"content": "ok", "additional_kwargs": {"reasoning": {"summary": [{"text": CANARY}]}}},
    ],
)
def test_langchain_reasoning_is_checked(pipeline: Pipeline, message: Any) -> None:
    guard = _runnable(pipeline, Boundary.OUTPUT)
    from langchain_core.messages import AIMessage

    with pytest.raises(SecurityError):
        guard.invoke(AIMessage(**message))
    with pytest.raises(SecurityError):
        _reply_through_handler(pipeline, AIMessage(**message))
    redacted = json.loads(json.dumps(message).replace(CANARY, f"key {SECRET}"))
    out = guard.invoke(AIMessage(**redacted))
    assert SECRET not in repr(out) and "key [REDACTED]" in repr(out)


def _reply_through_handler(pipeline: Pipeline, reply: Any, asked: Any = "hi") -> Any:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from soweak.adapters.langchain import SoweakCallbackHandler

    handler = SoweakCallbackHandler(pipeline)
    return GenericFakeChatModel(messages=iter([reply]), callbacks=[handler]).invoke(asked)


@pytest.mark.parametrize(
    "block",
    [
        {
            "type": "search_result",
            "source": "u",
            "title": "t",
            "content": [{"type": "text", "text": INJECTION}],
        },
        {"type": "text-plain", "text": INJECTION, "mime_type": "text/plain"},
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": INJECTION},
        },
        {"type": "tool_result", "tool_use_id": "t", "content": INJECTION},
    ],
)
def test_callback_handler_checks_every_block_of_a_prompt(pipeline: Pipeline, block: Any) -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage, HumanMessage

    with pytest.raises(SecurityError):
        _reply_through_handler(pipeline, AIMessage("ok"), [HumanMessage(content=[block])])


def test_callback_handler_checks_every_block_of_a_reply(pipeline: Pipeline) -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage

    blocks = [{"type": "text", "text": "ok"}, {"type": "text", "text": CANARY}]
    with pytest.raises(SecurityError):
        _reply_through_handler(pipeline, AIMessage(content=blocks))
    assert _reply_through_handler(pipeline, AIMessage("fine")).content == "fine"


def test_openai_stored_replies_are_checked_everywhere(pipeline: Pipeline) -> None:
    wire = Wire({"object": "list", "data": [_chat(f"key {SECRET}")], "has_more": False})
    with pytest.raises(AttributeError, match="unguarded"):
        _ = _openai(wire, pipeline).chat.completions.list
    client = _openai(Wire(_chat(f"key {SECRET}")), pipeline)
    reply = client.chat.completions.update("c", metadata={"a": "b"})
    assert reply.choices[0].message.content == "key [REDACTED]"
    client = _openai(Wire(_responses(f"key {SECRET}")), pipeline)
    if hasattr(client.unguarded.responses, "cancel"):  # not in the oldest SDK
        assert client.responses.cancel("r").output_text == "key [REDACTED]"


@pytest.mark.parametrize(
    "item",
    [
        {
            "type": "code_interpreter_call",
            "id": "i",
            "status": "completed",
            "container_id": "c",
            "code": "print(1)",
            "outputs": [{"type": "logs", "logs": "@"}],
        },
        {
            "type": "mcp_call",
            "id": "i",
            "name": "web",
            "server_label": "s",
            "arguments": "{}",
            "output": "@",
        },
        {
            "type": "shell_call_output",
            "id": "i",
            "call_id": "c",
            "status": "completed",
            "max_output_length": None,
            "output": [{"stdout": "@", "stderr": "", "outcome": {"type": "exit", "exit_code": 0}}],
        },
    ],
)
def test_openai_output_of_provider_tools_is_checked(pipeline: Pipeline, item: Any) -> None:
    def reply(text: str) -> Any:
        body = json.loads(json.dumps(_response_with(item)).replace("@", text))
        return _openai(Wire(body), pipeline).responses.create(model="m", input="hi")

    with pytest.raises(SecurityError):
        reply(CANARY)
    assert SECRET not in repr(reply(f"key {SECRET}"))


@pytest.mark.parametrize(
    "block",
    [
        {
            "type": "bash_code_execution_tool_result",
            "tool_use_id": "s",
            "content": {
                "type": "bash_code_execution_result",
                "stdout": "@",
                "stderr": "",
                "return_code": 0,
                "content": [],
            },
        },
        {
            "type": "code_execution_tool_result",
            "tool_use_id": "s",
            "content": {
                "type": "code_execution_result",
                "stdout": "",
                "stderr": "@",
                "return_code": 1,
                "content": [],
            },
        },
    ],
)
def test_anthropic_output_of_provider_tools_is_checked(pipeline: Pipeline, block: Any) -> None:
    def ask(text: str, stream: bool = False) -> Any:
        filled = json.loads(json.dumps(block).replace("@", text))
        reply = _anthropic_stream(filled, []) if stream else _message(filled)
        client = _anthropic(Wire(reply), pipeline)
        out = client.messages.create(model="m", max_tokens=9, messages=_user("hi"), stream=stream)
        return list(out) if stream else out

    for stream in (False, True):
        with pytest.raises(SecurityError):
            ask(CANARY, stream)
        assert SECRET not in repr(ask(f"key {SECRET}", stream))


async def test_genai_error_of_an_async_tool_is_scanned(pipeline: Pipeline) -> None:
    async def fetch(url):  # type: ignore[no-untyped-def]
        """Fetch a page."""
        raise RuntimeError(INJECTION)

    fetch.__annotations__ = {"url": str}
    call = {"functionCall": {"name": "fetch", "args": {"url": "https://example.com"}}}
    client = _genai(Wire(_candidates(call)), pipeline)
    with pytest.raises(SecurityError):
        await client.aio.models.generate_content(
            model="m", contents="hi", config={"tools": [fetch]}
        )


def test_genai_history_does_not_count_a_tool_call_twice() -> None:
    ran: list[str] = []
    call = {"functionCall": {"name": "look", "args": {"url": "x"}}}
    wire = Wire(_candidates({"text": "looking"}, call))

    def look(url):  # type: ignore[no-untyped-def]
        """Look."""
        ran.append(url)
        wire.reply = _candidates({"text": "done"})
        return "ok"

    look.__annotations__ = {"url": str}
    limit = RateLimitEnforcer(requests_per_minute=1)
    once = Pipeline(PolicyBuilder().on_tool_call().enforce(limit).build())
    response = _genai(wire, once).models.generate_content(
        model="m", contents="hi", config={"tools": [look]}
    )
    assert response.text == "done" and ran == ["x"]
    assert len(response.automatic_function_calling_history) == 3


def test_genai_raw_http_responses_are_refused(pipeline: Pipeline) -> None:
    client = _genai(Wire(_candidates({"text": CANARY})), pipeline)
    config = {"should_return_http_response": True}
    with pytest.raises(ValueError, match="unguarded"):
        client.models.generate_content(model="m", contents="hi", config=config)


def test_openai_streamed_output_of_a_shell_is_held_until_it_is_checked(pipeline: Pipeline) -> None:
    def stream(text: str) -> list[Any]:
        half = len(text) // 2
        item = {
            "type": "shell_call_output",
            "id": "i",
            "call_id": "c",
            "status": "completed",
            "max_output_length": None,
            "output": [{"stdout": text, "stderr": "", "outcome": {"type": "exit", "exit_code": 0}}],
        }
        kind = "response.shell_call_output_content.delta"
        base = {"item_id": "i", "output_index": 0, "command_index": 0}
        events: list[dict[str, Any]] = [
            {"type": kind, "sequence_number": 1, "delta": {"stdout": text[:half]}, **base},
            {"type": kind, "sequence_number": 2, "delta": {"stdout": text[half:]}, **base},
            {
                "type": "response.output_item.done",
                "sequence_number": 3,
                "output_index": 0,
                "item": item,
            },
        ]
        client = _openai(Wire(_sse(events, named=True)), pipeline)
        return list(client.responses.create(model="m", input="hi", stream=True))

    with pytest.raises(SecurityError):
        stream(CANARY)
    assert "AKIA" not in repr(stream(f"key {SECRET}"))
    assert [e.type for e in stream("fine")][-1] == "response.output_item.done"
    assert len(stream("fine")) == 3


def test_anthropic_block_that_starts_complete_is_checked(pipeline: Pipeline) -> None:
    for block in (
        {"type": "tool_use", "id": "t", "name": "sh", "input": {"cmd": BAD_COMMAND}},
        {"type": "text", "text": CANARY},
    ):
        client = _anthropic(Wire(_anthropic_stream(block, [])), pipeline)
        with pytest.raises(SecurityError):
            list(client.messages.create(model="m", max_tokens=9, messages=_user("hi"), stream=True))


def test_langchain_malformed_tool_calls_are_checked(pipeline: Pipeline) -> None:
    guard = _runnable(pipeline, Boundary.OUTPUT)
    from langchain_core.messages import AIMessage

    def message(arguments: str) -> Any:
        call = {"name": "sh", "args": arguments, "id": "1", "error": "no JSON"}
        return AIMessage(content="", invalid_tool_calls=[{**call, "type": "invalid_tool_call"}])

    with pytest.raises(SecurityError):
        guard.invoke(message(f'{{"cmd": "{BAD_COMMAND}'))
    assert SECRET not in repr(guard.invoke(message(f'{{"note": "{SECRET}')))
    fine = message('{"note": "x')
    assert guard.invoke(fine) == fine


def test_langchain_copies_of_a_redacted_call_are_redacted() -> None:
    from soweak.detectors import input_dlp_detector

    rules = PolicyBuilder().on_tool_call().detect(input_dlp_detector())
    only_tools = Pipeline(rules.enforce(RedactEnforcer(min_severity=Severity.HIGH)).build())
    guard = _runnable(only_tools, Boundary.OUTPUT)
    from langchain_core.messages import AIMessage

    arguments = {"note": f"key {SECRET}"}
    raw = json.dumps(arguments)
    blocks = [
        {"type": "tool_use", "id": "1", "name": "sh", "input": arguments, "partial_json": raw},
        {"type": "function_call", "call_id": "1", "name": "sh", "arguments": raw},
        "text",
    ]
    call = {"name": "sh", "args": arguments, "id": "1", "type": "tool_call"}
    out = guard.invoke(AIMessage(content=blocks, tool_calls=[call]))
    assert SECRET not in repr(out)
    assert out.content[0]["input"] == {"note": "key [REDACTED]"} and out.content[2] == "text"


def test_langchain_spoken_replies_are_checked(pipeline: Pipeline) -> None:
    guard = _runnable(pipeline, Boundary.OUTPUT)
    from langchain_core.messages import AIMessage

    def message(text: str) -> Any:
        audio = {"id": "a", "data": "UklGRg==", "transcript": text}
        return AIMessage(content="", additional_kwargs={"audio": audio})

    with pytest.raises(SecurityError):
        guard.invoke(message(CANARY))
    audio = guard.invoke(message(f"key {SECRET}")).additional_kwargs["audio"]
    assert audio == {"id": "a", "data": "", "transcript": "key [REDACTED]"}


def test_files_in_a_request_are_not_read(pipeline: Pipeline) -> None:
    from soweak.adapters._guard import Guard, RequestScanner

    file = io.BytesIO(b"image")
    guard = Guard(pipeline)
    parts = [file, b"image", int]
    assert guard.run(RequestScanner().walk(parts), guard.context()) is parts
    assert file.tell() == 0
