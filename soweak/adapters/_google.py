"""Response scanning shared by the two Google SDK adapters."""

from __future__ import annotations

from typing import Any

from soweak.adapters._guard import Steps, TextGates, clone, output_text, tool_call


def _parts(response: Any) -> list[tuple[int, Any]]:
    """``(candidate index, part)`` for every part in a response."""
    found = []
    for index, candidate in enumerate(getattr(response, "candidates", None) or []):
        content = getattr(candidate, "content", None)
        found += [(index, part) for part in getattr(content, "parts", None) or []]
    return found


def _scan_function_call(part: Any) -> Steps[None]:
    call = getattr(part, "function_call", None)
    if call and getattr(call, "name", None):
        arguments = {key: call.args[key] for key in call.args or {}}
        new = yield from tool_call(call.name, arguments)
        if new is not arguments:
            call.args = new


def scan_response(response: Any) -> Steps[Any]:
    parts = _parts(response)
    if getattr(response, "candidates", None) is None:
        yield from output_text(response, "text")
    for _, part in parts:
        redacted = yield from output_text(part, "text")
        if redacted and getattr(response, "parsed", None) is not None:
            response.parsed = None  # built from the text before redaction
        yield from _scan_function_call(part)
    return response


class ResponseStream:
    """Rewrites streamed ``GenerateContentResponse`` chunks.

    Runs one chunk behind, so that held-back text can go out with the last
    chunk. ``finish_reason`` can't be used to spot the end: the API may set it
    on every chunk.
    """

    def __init__(self, gates: TextGates) -> None:
        self._gates = gates
        self._last: dict[Any, Any] = {}  # channel -> chunk to copy for late text
        self._pending: Any = None

    def feed(self, chunk: Any) -> Steps[list[Any]]:
        for index, part in _parts(chunk):
            yield from _scan_function_call(part)
            text = getattr(part, "text", None)
            if text:
                key = _channel(index, part)
                if key not in self._last:
                    self._last[key] = clone(chunk)
                part.text = yield from self._gates.feed(key, text)
        ready, self._pending = self._pending, chunk
        return [] if ready is None else [ready]

    def close(self) -> Steps[list[Any]]:
        out: list[Any] = []
        for key in self._gates.open:
            rest = yield from self._gates.finish(key)
            if not rest:
                continue
            mine = [p for i, p in _parts(self._pending) if _is_text(p) and _channel(i, p) == key]
            if mine:
                mine[-1].text += rest
                continue
            late = clone(self._last[key])
            for index, part in _parts(late):
                if _is_text(part):
                    part.text, rest = (rest, "") if _channel(index, part) == key else ("", rest)
            for candidate in late.candidates:
                candidate.finish_reason = None
            out.append(late)
        return out if self._pending is None else [*out, self._pending]


def _channel(index: int, part: Any) -> tuple[int, bool]:
    return index, bool(getattr(part, "thought", False))


def _is_text(part: Any) -> bool:
    return isinstance(getattr(part, "text", None), str) and not getattr(part, "function_call", None)
