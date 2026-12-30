"""Anthropic adapter.

Install with ``pip install soweak[anthropic]``.

:class:`SecureAnthropic` wraps an ``Anthropic`` or ``AsyncAnthropic`` client.
Every ``messages.create`` call has its messages (tool results and documents
included) scanned at the input boundary, the model's text at the output
boundary (or the stream boundary when streaming) and its tool use at the
tool-call boundary. Redactions are applied in both directions.
"""

from __future__ import annotations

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
    output_text,
    require_version,
    tool_call,
    tool_result,
    unchanged,
)
from soweak.adapters.errors import SecurityError
from soweak.core.pipeline import Pipeline

try:  # pragma: no cover - optional dep
    import anthropic  # noqa: F401  (presence check only)
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "anthropic integration requires `anthropic>=0.34`; "
        "install with: pip install soweak[anthropic]"
    ) from e


require_version("anthropic", "0.34", extra="anthropic")


class SecureAnthropic(Forwarding):
    """Wraps an Anthropic client and applies a soweak Pipeline to it.

    Example::

        from anthropic import Anthropic
        from soweak.adapters.anthropic import SecureAnthropic

        client = SecureAnthropic(Anthropic(), pipeline=my_pipeline)
        resp = client.messages.create(
            model="claude-sonnet-5-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": "..."}],
        )

    ``context``, ``scan_every_chars`` and ``holdback_chars`` work as in
    :class:`~soweak.adapters.openai.SecureOpenAI`.

    The ``system`` prompt is your own text and often mentions the very phrases
    the injection patterns look for, so it is not scanned unless you pass
    ``scan_system=True`` (useful when it contains user data).

    ``messages.stream()``, ``beta`` and other generation APIs that soweak
    doesn't guard are refused; :attr:`unguarded` is the original client.
    """

    _forward = frozenset(
        {"api_key", "auth_token", "base_url", "close", "is_closed", "max_retries", "models"}
        | {"timeout"}
    )

    def __init__(
        self,
        client: Any,
        pipeline: Pipeline,
        *,
        context: ContextSource = None,
        scan_system: bool = False,
        scan_every_chars: int = 200,
        holdback_chars: int = 100,
    ) -> None:
        self._raw = client
        self._guard = Guard(pipeline, context, scan_every_chars, holdback_chars)
        self._scan_system = scan_system
        self.messages = _Messages(client.messages, self._guard, scan_system)

    @property
    def unguarded(self) -> Any:
        """The original client, without any scanning."""
        return self._raw

    def with_options(self, **options: Any) -> SecureAnthropic:
        """Like the SDK's ``with_options``; the new client is guarded too."""
        client = self._raw.with_options(**options)
        return type(self)(client, scan_system=self._scan_system, **self._guard.settings)

    copy = with_options

    def __enter__(self) -> SecureAnthropic:
        self._raw.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._raw.__exit__(*exc)

    async def __aenter__(self) -> SecureAnthropic:
        await self._raw.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self._raw.__aexit__(*exc)


class _Messages(Forwarding):
    def __init__(self, messages: Any, guard: Guard, scan_system: bool) -> None:
        self._raw = messages
        self._guard = guard
        self._fields = ("system", "messages") if scan_system else ("messages",)

    def create(self, **kwargs: Any) -> Any:
        return self._call(self._raw.create, kwargs)

    def parse(self, **kwargs: Any) -> Any:
        return self._call(self._raw.parse, kwargs)

    def count_tokens(self, **kwargs: Any) -> Any:
        return self._guard.call(
            self._raw.count_tokens,
            (),
            kwargs,
            request=lambda sent: RequestScanner(count=False).fields(sent, *self._fields),
            response=unchanged,
        )

    def _call(self, method: Any, kwargs: dict[str, Any]) -> Any:
        if kwargs.get("system", ...) is None:
            del kwargs["system"]  # the API has no null system prompt
        return self._guard.call(
            method,
            (),
            kwargs,
            request=lambda sent: RequestScanner().fields(sent, *self._fields),
            response=_scan_message,
            stream=_MessageStream if kwargs.get("stream") else None,
        )


def _scan_message(response: Any) -> Steps[Any]:
    for block in getattr(response, "content", None) or []:
        # A redacted thinking block no longer matches its signature, so the API
        # rejects it if it is sent back. That is safer than showing the secret.
        redacted = yield from output_text(block, "text", "thinking")
        if redacted and getattr(block, "parsed_output", None) is not None:
            block.parsed_output = None
        if _is_tool_use(block):
            block.input = yield from tool_call(block.name, block.input)
        yield from _scan_result(block)
    return response


def _scan_result(block: Any, boundaries: Boundaries = ON_OUTPUT) -> Steps[None]:
    """The result of a tool that ran at Anthropic: code execution, web search."""
    if str(getattr(block, "type", "")).endswith("tool_result"):
        yield from tool_result(block, boundaries)


def _is_tool_use(block: Any) -> bool:
    return str(getattr(block, "type", "")).endswith("tool_use")


class _MessageStream:
    """Rewrites raw message stream events."""

    _TEXT = {"text_delta": "text", "thinking_delta": "thinking"}

    def __init__(self, gates: TextGates) -> None:
        self._gates = gates
        self._last: dict[Any, Any] = {}  # channel -> delta event to copy for late text
        self._calls: dict[int, HeldToolCall] = {}
        self._held: dict[int, list[Any]] = {}  # block index -> argument events

    def feed(self, event: Any) -> Steps[list[Any]]:
        kind = getattr(event, "type", None)
        if kind == "content_block_start":
            block = event.content_block
            yield from _scan_result(block, self._gates.boundaries)
            yield from output_text(block, "text", "thinking", boundaries=self._gates.boundaries)
            if _is_tool_use(block):
                self._calls[event.index] = HeldToolCall("partial_json", block.name)
                if block.input:  # normally it follows in pieces
                    block.input = yield from tool_call(block.name, block.input)
        elif kind == "content_block_delta":
            delta = event.delta
            if delta.type == "input_json_delta" and event.index in self._calls:
                self._calls[event.index].add(delta)
                self._held.setdefault(event.index, []).append(event)
                return []
            field = self._TEXT.get(delta.type)
            if field is not None:
                key = (event.index, field)
                if key not in self._last:
                    self._last[key] = clone(event)
                text = yield from self._gates.feed(key, getattr(delta, field))
                setattr(delta, field, text)
                return [event] if text else []
            # A signature follows the thinking it covers.
            return [*(yield from self._flush(event.index)), event]
        elif kind == "content_block_stop":
            return [*(yield from self._flush(event.index)), event]
        return [event]

    def close(self) -> Steps[list[Any]]:
        out: list[Any] = []
        for index in dict.fromkeys([k[0] for k in self._gates.open] + list(self._calls)):
            out += yield from self._flush(index)
        return out

    def _flush(self, index: int) -> Steps[list[Any]]:
        out: list[Any] = []
        for field in self._TEXT.values():
            rest = yield from self._gates.finish((index, field))
            if rest:
                late = clone(self._last[(index, field)])
                setattr(late.delta, field, rest)
                out.append(late)
        call = self._calls.pop(index, None)
        if call is not None:
            yield from call.scan()
        return out + self._held.pop(index, [])


__all__ = ["SecureAnthropic", "SecurityError"]
