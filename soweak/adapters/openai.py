"""OpenAI adapter.

Install with ``pip install soweak[openai]``.

:class:`SecureOpenAI` wraps an ``OpenAI`` or ``AsyncOpenAI`` client. Every
``chat.completions`` and ``responses`` call has its messages scanned at the
input boundary, the model's text at the output boundary (or the stream
boundary when streaming) and the model's tool calls at the tool-call boundary.
Redactions are applied to what is sent and to what you get back.
"""

from __future__ import annotations

import json
from typing import Any

from soweak.adapters._guard import (
    ON_OUTPUT,
    Boundaries,
    ContextSource,
    Forwarding,
    Guard,
    HeldToolCall,
    RequestScanner,
    Steps,
    TextGates,
    clone,
    drop_logprobs,
    output_text,
    read,
    require_version,
    tool_call,
    tool_result,
)
from soweak.adapters.errors import SecurityError
from soweak.core.content import iter_strings
from soweak.core.pipeline import Pipeline

try:  # pragma: no cover - optional dep
    import openai  # noqa: F401  (presence check only)
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "openai integration requires `openai>=1.66`; install with: pip install soweak[openai]"
    ) from e


require_version("openai", "1.66", extra="openai")


class SecureOpenAI(Forwarding):
    """Wraps an OpenAI client and applies a soweak Pipeline to it.

    Example::

        from openai import OpenAI
        from soweak.adapters.openai import SecureOpenAI

        client = SecureOpenAI(OpenAI(), pipeline=my_pipeline)
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "..."}],
        )

    ``context`` is a :class:`~soweak.Context`, or a function returning one, so
    that per-user budgets, rate limits and audit records work. Inside an
    :func:`~soweak.authorize` block that context is used, and a single call can
    pass its own as ``soweak_context=``.

    ``scan_every_chars`` and ``holdback_chars`` work as in
    :class:`~soweak.StreamingPipeline`.

    APIs that don't generate anything (``models``, ``files``, ``embeddings``,
    ...) are forwarded without scanning. Generation APIs that soweak doesn't
    guard are refused; :attr:`unguarded` is the original client.
    """

    _forward = frozenset(
        {
            "api_key",
            "base_url",
            "close",
            "containers",
            "embeddings",
            "files",
            "fine_tuning",
            "is_closed",
            "max_retries",
            "models",
            "moderations",
            "organization",
            "project",
            "timeout",
            "uploads",
            "vector_stores",
            "webhooks",
        }
    )

    def __init__(
        self,
        client: Any,
        pipeline: Pipeline,
        *,
        context: ContextSource = None,
        scan_every_chars: int = 200,
        holdback_chars: int = 100,
    ) -> None:
        self._raw = client
        self._guard = Guard(pipeline, context, scan_every_chars, holdback_chars)
        self.chat = _Chat(client.chat, self._guard)
        if hasattr(client, "responses"):
            self.responses = _Responses(client.responses, self._guard)

    @property
    def unguarded(self) -> Any:
        """The original client, without any scanning."""
        return self._raw

    def with_options(self, **options: Any) -> SecureOpenAI:
        """Like the SDK's ``with_options``; the new client is guarded too."""
        return type(self)(self._raw.with_options(**options), **self._guard.settings)

    copy = with_options

    def __enter__(self) -> SecureOpenAI:
        self._raw.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._raw.__exit__(*exc)

    async def __aenter__(self) -> SecureOpenAI:
        await self._raw.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self._raw.__aexit__(*exc)


class _Chat(Forwarding):
    def __init__(self, chat: Any, guard: Guard) -> None:
        self._raw = chat
        self.completions = _Completions(chat.completions, guard)


class _Completions(Forwarding):
    # "list" is refused: its pages hold whole replies.
    _forward = frozenset({"delete", "messages"})

    def __init__(self, completions: Any, guard: Guard) -> None:
        self._raw = completions
        self._guard = guard

    def create(self, **kwargs: Any) -> Any:
        return self._call(self._raw.create, kwargs)

    def parse(self, **kwargs: Any) -> Any:
        return self._call(self._raw.parse, kwargs)

    def retrieve(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(self._raw.retrieve, kwargs, args)

    def update(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(self._raw.update, kwargs, args)

    def _call(self, method: Any, kwargs: dict[str, Any], args: tuple[Any, ...] = ()) -> Any:
        if kwargs.get("stream") and "audio" in (kwargs.get("modalities") or ()):
            raise ValueError(_NO_AUDIO_STREAMS)
        return self._guard.call(
            method,
            args,
            kwargs,
            request=lambda sent: RequestScanner().fields(sent, "messages", "prediction"),
            response=_scan_completion,
            stream=_ChatStream if kwargs.get("stream") else None,
        )


_NO_AUDIO_STREAMS = (
    "soweak can't check streamed audio before it is played; "
    "don't stream it, or use client.unguarded"
)


def _scan_completion(response: Any) -> Steps[Any]:
    for choice in getattr(response, "choices", None) or []:
        message = getattr(choice, "message", None)
        redacted = yield from output_text(message, "content", "refusal")
        if redacted and message is not None and getattr(message, "parsed", None) is not None:
            message.parsed = None  # built from the text before redaction
        if redacted:
            drop_logprobs(choice)
        audio = getattr(message, "audio", None)
        if (yield from output_text(audio, "transcript")) and audio is not None:
            audio.data = ""  # the recording still says it
        calls = [getattr(c, "function", None) for c in getattr(message, "tool_calls", None) or []]
        for function in [*calls, getattr(message, "function_call", None)]:
            if function is not None:
                yield from _scan_arguments(function)
        for call in getattr(message, "tool_calls", None) or []:
            custom = getattr(call, "custom", None)
            if custom is not None:
                custom.input = yield from tool_call(custom.name, custom.input)
    return response


def _scan_arguments(call: Any) -> Steps[None]:
    before = call.arguments
    call.arguments = yield from tool_call(call.name, before)
    parsed = getattr(call, "parsed_arguments", None)
    if call.arguments != before and parsed is not None:
        call.parsed_arguments = _parsed_again(parsed, call.arguments)


def _parsed_again(parsed: Any, arguments: str) -> Any:
    """What ``parse()`` would have made of the redacted arguments; None if it can't."""
    try:
        data = json.loads(arguments)
        return type(parsed).model_validate(data) if hasattr(parsed, "model_validate") else data
    except ValueError:
        return None


class _ChatStream:
    """Rewrites ``chat.completion.chunk`` events."""

    _TEXT = ("content", "refusal")

    def __init__(self, gates: TextGates) -> None:
        self._gates = gates
        self._last: dict[Any, Any] = {}  # channel -> chunk to copy for late text
        self._held: dict[int, list[Any]] = {}  # choice -> chunks with tool calls
        self._calls: dict[tuple[int, Any], HeldToolCall] = {}

    def feed(self, chunk: Any) -> Steps[list[Any]]:
        out: list[Any] = []
        for choice in getattr(chunk, "choices", None) or []:
            delta = choice.delta
            if self._gates.active:
                drop_logprobs(choice)
            self._hold_tool_calls(chunk, choice)
            for name in self._TEXT:
                text = getattr(delta, name, None)
                if text:
                    key = (choice.index, name)
                    if key not in self._last:
                        self._last[key] = _only(chunk, choice)
                    setattr(delta, name, (yield from self._gates.feed(key, text)))
            if getattr(choice, "finish_reason", None):
                out += yield from self._finish(choice.index)
        return [*out, chunk]

    def close(self) -> Steps[list[Any]]:
        out: list[Any] = []
        for index in dict.fromkeys([k[0] for k in self._gates.open] + list(self._held)):
            out += yield from self._finish(index)
        return out

    def _finish(self, index: int) -> Steps[list[Any]]:
        out: list[Any] = []
        for name in self._TEXT:
            rest = yield from self._gates.finish((index, name))
            if rest:
                late = clone(self._last[(index, name)])
                for field in self._TEXT:
                    setattr(late.choices[0].delta, field, rest if field == name else None)
                out.append(late)
        for key in [k for k in self._calls if k[0] == index]:
            yield from self._calls.pop(key).scan()
        return out + self._held.pop(index, [])

    def _hold_tool_calls(self, chunk: Any, choice: Any) -> None:
        delta = choice.delta
        calls = getattr(delta, "tool_calls", None)
        legacy = getattr(delta, "function_call", None)
        if not calls and legacy is None:
            return
        held = _only(chunk, choice)
        held_delta = held.choices[0].delta
        held_delta.content = None
        self._held.setdefault(choice.index, []).append(held)
        for call in held_delta.tool_calls or []:
            self._collect((choice.index, call.index), call.function, "arguments")
            self._collect((choice.index, call.index), getattr(call, "custom", None), "input")
        if legacy is not None:
            self._collect((choice.index, "legacy"), held_delta.function_call, "arguments")
            delta.function_call = None
        delta.tool_calls = None

    def _collect(self, key: tuple[int, Any], fragment: Any, attribute: str) -> None:
        if fragment is None:
            return
        call = self._calls.setdefault(key, HeldToolCall(attribute))
        call.name = call.name or read(fragment, "name") or ""
        call.add(fragment)


def _only(chunk: Any, choice: Any) -> Any:
    """A copy of ``chunk`` with just this choice, not marked as finished."""
    copied = clone(chunk)
    copied.choices = [c for c in copied.choices if c.index == choice.index]
    copied.choices[0].finish_reason = None
    return copied


class _Responses(Forwarding):
    _forward = frozenset({"delete", "input_items"})

    def __init__(self, responses: Any, guard: Guard) -> None:
        self._raw = responses
        self._guard = guard

    def create(self, **kwargs: Any) -> Any:
        return self._call(self._raw.create, kwargs)

    def parse(self, **kwargs: Any) -> Any:
        return self._call(self._raw.parse, kwargs)

    def retrieve(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(self._raw.retrieve, kwargs, args)

    def cancel(self, *args: Any, **kwargs: Any) -> Any:
        return self._call(self._raw.cancel, kwargs, args)

    def _call(self, method: Any, kwargs: dict[str, Any], args: tuple[Any, ...] = ()) -> Any:
        return self._guard.call(
            method,
            args,
            kwargs,
            request=lambda sent: RequestScanner().fields(sent, "instructions", "input", "prompt"),
            response=_scan_response,
            stream=_ResponseStream if kwargs.get("stream") else None,
        )


def _scan_response(response: Any, boundaries: Boundaries = ON_OUTPUT) -> Steps[Any]:
    for item in getattr(response, "output", None) or []:
        yield from _scan_item(item, boundaries)
    return response


#: Calls that the provider has already run by itself; there is nothing to stop.
_PROVIDER_CALLS = frozenset(
    {
        "clock_call",
        "code_interpreter_call",
        "file_search_call",
        "image_generation_call",
        "web_search_call",
    }
)
_ITEM_FIELDS = frozenset({"call_id", "created_by", "id", "status", "type"})


def _scan_item(item: Any, boundaries: Boundaries = ON_OUTPUT) -> Steps[Any]:
    kind = str(getattr(item, "type", ""))
    if kind in ("function_call", "mcp_call", "mcp_approval_request"):
        yield from _scan_arguments(item)
    elif kind == "custom_tool_call":
        item.input = yield from tool_call(item.name, item.input)
    elif kind.endswith("_call") and kind not in _PROVIDER_CALLS:
        # Shell commands, patches, mouse clicks, and types added after this was
        # written: the whole item is checked as the arguments of a tool.
        yield from _scan_untyped_call(item, kind)
    yield from output_text(item, "code", boundaries=boundaries)
    if kind not in ("message", "reasoning"):
        yield from tool_result(item, boundaries)
        return item
    for part in [*(getattr(item, "content", None) or []), *(getattr(item, "summary", None) or [])]:
        redacted = yield from output_text(part, "text", "refusal", boundaries=boundaries)
        if redacted and getattr(part, "parsed", None) is not None:
            part.parsed = None
    return item


def _call_arguments(item: Any) -> dict[str, Any]:
    fields = item.model_dump(exclude_none=True)
    return {k: v for k, v in fields.items() if k not in _ITEM_FIELDS}


def _scan_untyped_call(item: Any, kind: str) -> Steps[None]:
    arguments = _call_arguments(item)
    new = yield from tool_call(kind, arguments)
    for field, value in arguments.items():
        if new[field] != value:
            setattr(item, field, _rebuild(getattr(item, field), new[field]))


def _rebuild(old: Any, new: Any) -> Any:
    """``new``, plain data, in the shape of ``old``."""
    if hasattr(old, "model_dump"):
        return type(old).construct(**new)
    if isinstance(old, list):
        return [_rebuild(o, n) for o, n in zip(old, new, strict=True)]
    return new


def _is_call_fragment(kind: str) -> bool:
    """``response.function_call_arguments.delta``, ``response.shell_call_command.done``, ..."""
    return "_call_" in kind and "code_interpreter_call" not in kind


class _ResponseStream:
    """Rewrites Responses API events."""

    def __init__(self, gates: TextGates) -> None:
        self._gates = gates
        self._boundaries = gates.boundaries
        self._last: dict[Any, Any] = {}  # channel -> delta event to copy for late text
        self._held: dict[Any, list[Any]] = {}  # output index -> argument events

    def feed(self, event: Any) -> Steps[list[Any]]:
        kind = str(getattr(event, "type", ""))
        if _is_call_fragment(kind):
            # Released with output_item.done, which carries the complete call.
            self._held.setdefault(event.output_index, []).append(event)
            return []
        if kind == "response.audio.delta" and self._gates.active:
            raise ValueError(_NO_AUDIO_STREAMS)
        if self._gates.active:
            drop_logprobs(event)
        if kind.endswith(".delta") and isinstance(getattr(event, "delta", None), str):
            key = self._channel(event, kind)
            if key not in self._last:
                self._last[key] = clone(event)
            event.delta = yield from self._gates.feed(key, event.delta)
            return [event] if event.delta else []
        out: list[Any] = []
        if kind.endswith(".done") and hasattr(event, "item_id"):
            out = yield from self._flush(self._channel(event, kind))
        yield from output_text(event, "text", "refusal", "code", boundaries=self._boundaries)
        part = getattr(event, "part", None)
        yield from output_text(part, "text", "refusal", boundaries=self._boundaries)
        item = getattr(event, "item", None)
        if item is not None and kind.endswith(".done"):
            out += yield from self._release(item, event.output_index)
        elif item is not None and any(iter_strings(_call_arguments(item))):
            # Announced before its arguments arrive, unless it is already complete.
            yield from _scan_item(item, self._boundaries)
        response = getattr(event, "response", None)
        if response is not None:
            yield from _scan_response(response, self._boundaries)
        return [*out, event]

    def close(self) -> Steps[list[Any]]:
        out: list[Any] = []
        for key in self._gates.open:
            out += yield from self._flush(key)
        # Arguments whose item never completed were never scanned: drop them.
        return out

    @staticmethod
    def _channel(event: Any, kind: str) -> tuple[Any, ...]:
        index = getattr(event, "content_index", None)
        if index is None:
            index = getattr(event, "summary_index", None)
        return (kind.rsplit(".", 1)[0], getattr(event, "item_id", None), index)

    def _flush(self, key: Any) -> Steps[list[Any]]:
        rest = yield from self._gates.finish(key)
        if not rest:
            return []
        late = clone(self._last[key])
        late.delta = rest
        return [late]

    def _release(self, item: Any, output_index: int) -> Steps[list[Any]]:
        held = self._held.pop(output_index, [])
        before = _call_arguments(item)
        yield from _scan_item(item, self._boundaries)
        if _call_arguments(item) != before:
            field = "arguments" if hasattr(item, "arguments") else "input"
            after = getattr(item, field, None)
            if not isinstance(after, str):
                return []  # shell commands: the finished item has the redacted ones
            deltas = [e for e in held if hasattr(e, "delta")]
            for i, event in enumerate(deltas):
                event.delta = after if i == 0 else ""
            for event in held:
                if hasattr(event, field):
                    setattr(event, field, after)
        return held


__all__ = ["SecureOpenAI", "SecurityError"]
