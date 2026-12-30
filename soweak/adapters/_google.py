"""Response scanning shared by the two Google SDK adapters."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

from soweak.adapters._guard import (
    ON_OUTPUT,
    Boundaries,
    Steps,
    TextGates,
    clone,
    output_text,
    tool_call,
)


def _candidates(response: Any) -> list[Any]:
    return list(getattr(response, "candidates", None) or [])


def _parts(candidate: Any) -> Any:
    return getattr(getattr(candidate, "content", None), "parts", None) or []


def _text_parts(response: Any) -> Iterator[tuple[int, int, Any]]:
    """``(candidate index, part index, part)`` for every text part in a response."""
    for i, candidate in enumerate(_candidates(response)):
        for j, part in enumerate(_parts(candidate)):
            if isinstance(getattr(part, "text", None), str) and not _function_call(part):
                yield i, j, part


def _function_call(part: Any) -> Any:
    call = getattr(part, "function_call", None)
    return call if call and getattr(call, "name", None) else None


def _scan_everything_else(
    candidate: Any, boundaries: Boundaries, again: bool = False
) -> Steps[None]:
    """Everything in a candidate that repeats or accompanies its text."""
    for part in _parts(candidate):
        call = _function_call(part)
        if call:
            arguments = {key: call.args[key] for key in call.args or {}}
            new = yield from tool_call(call.name, arguments, again)
            if new is not arguments:
                call.args = new
        code = getattr(part, "executable_code", None)
        yield from output_text(code, "code", boundaries=boundaries)
        result = getattr(part, "code_execution_result", None)
        yield from output_text(result, "output", boundaries=boundaries)
    grounding = getattr(candidate, "grounding_metadata", None)
    for support in getattr(grounding, "grounding_supports", None) or []:
        yield from output_text(getattr(support, "segment", None), "text", boundaries=boundaries)


def _drop_logprobs(candidate: Any) -> None:
    """Log probabilities repeat the text token by token, so they go with it."""
    if getattr(candidate, "logprobs_result", None):
        candidate.logprobs_result = None


def _scan_history(response: Any, boundaries: Boundaries, seen: list[Any]) -> Steps[None]:
    """The turns between the request and this reply, when the SDK ran tools itself."""
    for content in getattr(response, "automatic_function_calling_history", None) or []:
        # What the tools returned was checked before the model got it.
        if getattr(content, "role", None) == "user" or any(content is c for c in seen):
            continue
        seen.append(content)
        for part in getattr(content, "parts", None) or []:
            yield from output_text(part, "text", boundaries=boundaries)
        yield from _scan_everything_else(SimpleNamespace(content=content), boundaries, again=True)


def _drop(response: Any, *names: str) -> None:
    for name in names:
        if getattr(response, name, None) is not None:
            setattr(response, name, None)


def scan_response(response: Any) -> Steps[Any]:
    yield from _scan_history(response, ON_OUTPUT, [])
    if getattr(response, "candidates", None) is None:
        yield from output_text(response, "text")
    for candidate in _candidates(response):
        for part in _parts(candidate):
            if (yield from output_text(part, "text")):
                _drop_logprobs(candidate)
                _drop(response, "parsed")  # built from the text before redaction
        yield from _scan_everything_else(candidate, ON_OUTPUT)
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
        self._history: list[Any] = []  # turns that were checked

    def feed(self, chunk: Any) -> Steps[list[Any]]:
        if self._gates.active:
            _drop(chunk, "parsed")  # it holds the text that is held back here
        yield from _scan_history(chunk, self._gates.boundaries, self._history)
        for candidate in _candidates(chunk):
            if self._gates.active:
                _drop_logprobs(candidate)
            yield from _scan_everything_else(candidate, self._gates.boundaries)
        for i, j, part in _text_parts(chunk):
            if part.text:
                key = _channel(i, part)
                if key not in self._last:
                    self._last[key] = _only(chunk, i, j)
                part.text = yield from self._gates.feed(key, part.text)
        ready, self._pending = self._pending, chunk
        return [] if ready is None else [ready]

    def close(self) -> Steps[list[Any]]:
        out: list[Any] = []
        for key in self._gates.open:
            rest = yield from self._gates.finish(key)
            if not rest:
                continue
            mine = [part for i, _, part in _text_parts(self._pending) if _channel(i, part) == key]
            if mine:
                mine[-1].text += rest
                continue
            late = self._last[key]
            for _, _, part in _text_parts(late):
                part.text = rest
            out.append(late)
        return out if self._pending is None else [*out, self._pending]


def _channel(index: int, part: Any) -> tuple[int, bool]:
    return index, bool(getattr(part, "thought", False))


def _only(chunk: Any, candidate_index: int, part_index: int) -> Any:
    """A copy of ``chunk`` with nothing but this part, not marked as finished."""
    copied = clone(chunk)
    _drop(copied, "automatic_function_calling_history")
    for i, candidate in enumerate(_candidates(copied)):
        parts = _parts(candidate)
        for j in reversed(range(len(parts))):
            if (i, j) != (candidate_index, part_index):
                del parts[j]
        candidate.finish_reason = None
        if getattr(candidate, "grounding_metadata", None):
            candidate.grounding_metadata = None
    return copied
