"""Shared machinery for the SDK adapters.

Scanning is written once, as generators ("steps") that yield a
:class:`Payload` and receive the :class:`Decision` for it. :class:`Guard`
drives them with ``Pipeline.run`` for sync clients and ``Pipeline.arun`` for
async ones, so both behave the same.
"""

from __future__ import annotations

import copy
import functools
import inspect
import json
import re
from collections.abc import AsyncIterator, Callable, Generator, Iterator
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Protocol, TypeVar

from soweak.adapters.errors import SecurityError
from soweak.agent import current_context
from soweak.core.content import render_tool_call
from soweak.core.enforcer import Action, Decision
from soweak.core.pipeline import Pipeline, StreamingPipeline, _partial, _StreamBuffer
from soweak.core.types import Boundary, Context, Payload

T = TypeVar("T")
Steps = Generator[Payload, Decision, T]
ContextSource = Context | Callable[[], Context] | None


def require_version(package: str, minimum: str, extra: str) -> None:
    """Refuse an SDK release that the adapter can't guard completely.

    Old releases hand over newer fields, such as tool calls, as plain dicts that
    the adapter would not look into.
    """

    def numbers(text: str) -> list[int]:
        return [int(n) for n in re.findall(r"\d+", text)[:3]]

    try:
        found = version(package)
    except PackageNotFoundError:
        return  # vendored or installed in an unusual way: nothing to compare
    if numbers(found) < numbers(minimum):
        raise ImportError(
            f"this adapter requires {package}>={minimum}, found {found}; "
            f"install with: pip install -U 'soweak[{extra}]'"
        )


class ToolAborted(BaseException):
    """Carries a SecurityError out of an SDK's own tool loop.

    SDKs that run tools themselves catch ``Exception`` and hand the error text
    to the model, which would turn a block into just another tool result.
    """

    def __init__(self, error: SecurityError) -> None:
        super().__init__(str(error))
        self.error = error


# ---------------------------------------------------------------------------
# Running steps
# ---------------------------------------------------------------------------


class Guard:
    """A pipeline plus the default request context of one wrapped client."""

    def __init__(
        self,
        pipeline: Pipeline,
        context: ContextSource = None,
        scan_every_chars: int = 200,
        holdback_chars: int = 100,
    ) -> None:
        self.pipeline = pipeline
        self.default_context = context
        self.streaming = StreamingPipeline(
            pipeline, scan_every_chars=scan_every_chars, holdback_chars=holdback_chars
        )

    @property
    def settings(self) -> dict[str, Any]:
        """Keyword arguments that give another wrapped client the same settings."""
        return {
            "pipeline": self.pipeline,
            "context": self.default_context,
            "scan_every_chars": self.streaming.scan_every_chars,
            "holdback_chars": self.streaming.holdback_chars,
        }

    def context(self, override: Context | None = None) -> Context:
        """Per-call context, else ``authorize()``, else the client's, else a new one."""
        default = self.default_context
        return (
            override or current_context() or (default() if callable(default) else default)
        ) or Context()

    def run(self, steps: Steps[T], ctx: Context) -> T:
        try:
            payload = next(steps)
            while True:
                payload = _advance(steps, self.pipeline.run(payload, ctx))
        except StopIteration as stop:
            result: T = stop.value
            return result

    async def arun(self, steps: Steps[T], ctx: Context) -> T:
        try:
            payload = next(steps)
            while True:
                payload = _advance(steps, await self.pipeline.arun(payload, ctx))
        except StopIteration as stop:
            result: T = stop.value
            return result

    def call(
        self,
        method: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        request: Callable[[dict[str, Any]], Steps[dict[str, Any]]],
        response: Callable[[Any], Steps[Any]],
        stream: Callable[[TextGates], StreamRewriter] | None = None,
    ) -> Any:
        """Scan the request, call the SDK, scan the response.

        Returns an awaitable when ``method`` is async. ``stream`` is given when
        the response is a stream of events.
        """
        ctx = self.context(kwargs.pop("soweak_context", None))
        if inspect.iscoroutinefunction(inspect.unwrap(method)):
            return self._acall(method, args, kwargs, ctx, request, response, stream)
        sent = self.run(request(kwargs), ctx)
        try:
            result = method(*args, **sent)
        except ToolAborted as aborted:
            raise aborted.error from None
        if stream is not None:
            return GuardedStream(result, stream(TextGates(self.streaming)), self, ctx)
        return self.run(response(result), ctx)

    async def _acall(
        self,
        method: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        ctx: Context,
        request: Callable[[dict[str, Any]], Steps[dict[str, Any]]],
        response: Callable[[Any], Steps[Any]],
        stream: Callable[[TextGates], StreamRewriter] | None,
    ) -> Any:
        sent = await self.arun(request(kwargs), ctx)
        try:
            result = await method(*args, **sent)
        except ToolAborted as aborted:
            raise aborted.error from None
        if stream is not None:
            return AsyncGuardedStream(result, stream(TextGates(self.streaming)), self, ctx)
        return await self.arun(response(result), ctx)

    def wrap_tool(self, fn: Callable[..., Any], ctx: Context) -> Callable[..., Any]:
        """Check a tool function that the SDK will call by itself."""
        name = getattr(fn, "__name__", "tool")

        def bind(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
            return dict(inspect.signature(fn).bind(*args, **kwargs).arguments)

        # Unwrapped: before 3.12 a decorated async tool may look like a sync one.
        if inspect.iscoroutinefunction(inspect.unwrap(fn)):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                try:
                    arguments = await self.arun(tool_call(name, bind(args, kwargs)), ctx)
                    result = await fn(**arguments)
                    return await self.arun(RequestScanner().walk(result, every_key=True), ctx)
                except SecurityError as e:
                    raise ToolAborted(e) from None

            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                arguments = self.run(tool_call(name, bind(args, kwargs)), ctx)
                result = fn(**arguments)
                return self.run(RequestScanner().walk(result, every_key=True), ctx)
            except SecurityError as e:
                raise ToolAborted(e) from None

        return wrapper


def _advance(steps: Steps[Any], decision: Decision) -> Payload:
    """Hand a decision to the steps; a refusal is raised at their ``yield``."""
    return steps.send(decision) if decision.allowed else steps.throw(SecurityError(decision))


def refuse(decision: Decision, reason: str) -> SecurityError:
    """A SecurityError for a decision the adapter has no way to apply."""
    return SecurityError(replace(decision, action=Action.BLOCK, reason=reason))


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

#: Request fields that carry text for the model. Everything else (ids, urls,
#: base64 data, roles) is left alone.
_CONTENT_KEYS = frozenset(
    {
        "arguments",
        "code",
        "command",
        "commands",
        "content",
        "context",
        "diff",
        "input",
        "instructions",
        "logs",
        "output",
        "parts",
        "refusal",
        "result",
        "source",
        "stderr",
        "stdout",
        "text",
        "title",
        # containers of the above
        "action",
        "code_execution_result",
        "codeExecutionResult",
        "executable_code",
        "executableCode",
        "function",
        "function_call",
        "function_response",
        "functionCall",
        "functionResponse",
        "operation",
        "outputs",
        "results",
        "summary",
        "tool_calls",
    }
)

#: Free-form tool data: below these keys every string is content.
_TOOL_DATA_KEYS = frozenset({"args", "arguments", "input", "response", "variables"})


class RequestScanner:
    """Runs request text through the INPUT boundary, applying redactions.

    Works on copies; the caller's messages are never modified. The pieces of
    one request are numbered in ``payload.metadata["part"]`` so that rate
    limits count the request once, or not at all with ``count=False``.
    """

    def __init__(self, count: bool = True) -> None:
        self._parts = 0 if count else 1

    def fields(self, request: dict[str, Any], *names: str) -> Steps[dict[str, Any]]:
        """Scan the named top-level fields of ``request``."""
        request = dict(request)
        for name in names:
            if request.get(name) is not None:
                request[name] = yield from self.walk(request[name])
        if not self._parts:
            # Nothing to scan (images only, say): budgets and limits still apply.
            yield from self.text("")
        return request

    def text(self, text: str) -> Steps[str]:
        metadata = {"part": self._parts} if self._parts else {}
        self._parts += 1
        decision = yield Payload(Boundary.INPUT, text=text, metadata=metadata)
        return decision.payload.text

    def walk(self, value: Any, every_key: bool = False) -> Steps[Any]:
        if isinstance(value, str):
            return (yield from self.text(value)) if value.strip() else value
        plain = _as_plain(value)
        if isinstance(plain, dict):
            changed: dict[Any, Any] = {}
            for key, item in plain.items():
                if key == "result" and plain.get("type") == "image_generation_call":
                    continue  # base64
                tool_data = key in _TOOL_DATA_KEYS and isinstance(item, dict)
                inline = key == "data" and plain.get("type") == "text"
                if every_key or tool_data or inline or key in _CONTENT_KEYS:
                    new = yield from self.walk(item, every_key or tool_data)
                    if new is not item:
                        changed[key] = new
            return {**plain, **changed} if changed else value
        if isinstance(plain, (list, tuple, Iterator)):
            items = list(plain)
            new_items = []
            for item in items:
                new_items.append((yield from self.walk(item, every_key)))
            same = isinstance(plain, (list, tuple)) and all(
                a is b for a, b in zip(items, new_items, strict=True)
            )
            return value if same else new_items
        return value


def _as_plain(value: Any) -> Any:
    """SDK message objects (pydantic or proto-plus) as plain dicts."""
    if isinstance(value, type):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_unset=True)
    to_dict = getattr(type(value), "to_dict", None)
    if to_dict is not None and (hasattr(value, "parts") or hasattr(value, "text")):
        return to_dict(value)
    return value


# ---------------------------------------------------------------------------
# Responses
# ---------------------------------------------------------------------------


#: Boundaries whose rules a finished piece of model text has to pass.
Boundaries = tuple[Boundary, ...]
ON_OUTPUT: Boundaries = (Boundary.OUTPUT,)


def output_text(obj: Any, *names: str, boundaries: Boundaries = ON_OUTPUT) -> Steps[bool]:
    """Scan string attributes as model output; True if any was rewritten."""
    changed = False
    for name in names:
        for boundary in boundaries:
            text = getattr(obj, name, None)
            if not isinstance(text, str) or not text.strip():
                break
            decision = yield Payload(boundary, text=text)
            if decision.payload.text != text:
                setattr(obj, name, decision.payload.text)
                changed = True
    if changed:
        drop_logprobs(obj)
    return changed


def unchanged(response: Any) -> Steps[Any]:
    """For responses that contain no model output, such as a token count."""
    return response
    yield  # makes this a generator, like every other step


def drop_logprobs(obj: Any) -> None:
    """Log probabilities repeat the text token by token, so they go with it."""
    logprobs = getattr(obj, "logprobs", None)
    if logprobs:
        obj.logprobs = [] if isinstance(logprobs, list) else None


def tool_call(name: str, arguments: Any) -> Steps[Any]:
    """Scan one tool call; returns its arguments, redacted if the policy says so."""
    parsed: Any = arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except ValueError:
            parsed = None
    if not isinstance(parsed, dict):
        parsed = {"_raw": arguments}
    text = render_tool_call(name, parsed)
    decision = yield Payload(Boundary.TOOL_CALL, text=text, raw={"tool": name, "arguments": parsed})
    if decision.payload.text == text:
        return arguments
    new = decision.payload.raw["arguments"]
    if new == parsed:
        raise refuse(decision, "a rule rewrote a tool call but not its arguments")
    if "_raw" in parsed:
        return new["_raw"]
    return json.dumps(new) if isinstance(arguments, str) else new


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------


class StreamRewriter(Protocol):
    """Turns SDK stream events into scanned ones."""

    def feed(self, event: Any) -> Steps[list[Any]]:
        """Events to release now that ``event`` has arrived."""

    def close(self) -> Steps[list[Any]]:
        """Events to release when the source ends."""


class TextGates:
    """One hold-back buffer per text channel (choice, content block, ...)."""

    def __init__(self, settings: StreamingPipeline) -> None:
        self._settings = settings
        self._boundary = settings._active_boundary()
        self._buffers: dict[Any, _StreamBuffer] = {}

    @property
    def active(self) -> bool:
        """Whether the policy has any rules for streams."""
        return self._boundary is not None

    @property
    def boundaries(self) -> Boundaries:
        """Rules for events that carry a finished text: those of the deltas, and OUTPUT."""
        if self._boundary in (None, Boundary.OUTPUT):
            return ON_OUTPUT
        return (self._boundary, Boundary.OUTPUT)

    def feed(self, key: Any, text: str) -> Steps[str]:
        """Add text; returns what has been scanned and may be released."""
        if self._boundary is None:
            return text
        buffer = self._buffers.get(key)
        if buffer is None:
            buffer = _StreamBuffer(self._settings.scan_every_chars, self._settings.holdback_chars)
            self._buffers[key] = buffer
        due = buffer.add(text)
        if due is None:
            return ""
        return buffer.accept((yield _partial(self._boundary, due)))

    def finish(self, key: Any) -> Steps[str]:
        """Scan the complete text of a channel; returns the part still held back."""
        buffer = self._buffers.pop(key, None)
        if buffer is None or self._boundary is None:
            return ""
        decision = yield Payload(self._boundary, text=buffer.complete())
        return buffer.accept(decision, final=True)

    @property
    def open(self) -> list[Any]:
        return list(self._buffers)


class HeldToolCall:
    """Streamed argument fragments of one tool call, held until it is complete."""

    def __init__(self, attribute: str, name: str = "") -> None:
        self._attribute = attribute
        self.name = name
        self._fragments: list[Any] = []

    def add(self, fragment: Any) -> None:
        self._fragments.append(fragment)

    def scan(self) -> Steps[None]:
        parts = [read(f, self._attribute) or "" for f in self._fragments]
        arguments = "".join(parts)
        new = yield from tool_call(self.name, arguments)
        if new != arguments:
            for i, fragment in enumerate(self._fragments):
                piece = new if i == 0 else ""
                if isinstance(fragment, dict):
                    fragment[self._attribute] = piece
                else:
                    setattr(fragment, self._attribute, piece)


def read(obj: Any, name: str) -> Any:
    """A field of an SDK object, or of the dict an older SDK makes of a new type."""
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


class _StreamProxy:
    """Attributes of the SDK stream object that don't carry the reply."""

    _source: Any
    _forward = frozenset({"prompt_feedback", "request_id", "response", "usage_metadata"})

    def __getattr__(self, name: str) -> Any:
        if name in self._forward:
            return getattr(self._source, name)
        raise AttributeError(
            f"{name!r} is not available on a guarded stream; iterate over the stream instead"
        )


class GuardedStream(_StreamProxy):
    """Iterates over an SDK stream, releasing only scanned events."""

    def __init__(self, source: Any, rewriter: StreamRewriter, guard: Guard, ctx: Context) -> None:
        self._source = source
        self._events = self._run(source, rewriter, guard, ctx)

    @staticmethod
    def _run(source: Any, rewriter: StreamRewriter, guard: Guard, ctx: Context) -> Iterator[Any]:
        try:
            for event in source:
                yield from guard.run(rewriter.feed(event), ctx)
            yield from guard.run(rewriter.close(), ctx)
        except ToolAborted as aborted:
            raise aborted.error from None
        finally:
            if hasattr(source, "close"):
                source.close()

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        return next(self._events)

    def __enter__(self) -> GuardedStream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._events.close()  # type: ignore[attr-defined]
        if hasattr(self._source, "close"):
            self._source.close()


class AsyncGuardedStream(_StreamProxy):
    """Async counterpart of :class:`GuardedStream`."""

    def __init__(self, source: Any, rewriter: StreamRewriter, guard: Guard, ctx: Context) -> None:
        self._source = source
        self._events = self._run(source, rewriter, guard, ctx)

    @staticmethod
    async def _run(
        source: Any, rewriter: StreamRewriter, guard: Guard, ctx: Context
    ) -> AsyncIterator[Any]:
        try:
            async for event in source:
                for out in await guard.arun(rewriter.feed(event), ctx):
                    yield out
            for out in await guard.arun(rewriter.close(), ctx):
                yield out
        except ToolAborted as aborted:
            raise aborted.error from None
        finally:
            await _aclose(source)

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        return await self._events.__anext__()

    async def __aenter__(self) -> AsyncGuardedStream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self._events.aclose()  # type: ignore[attr-defined]
        await _aclose(self._source)


async def _aclose(source: Any) -> None:
    close = getattr(source, "close", None) or getattr(source, "aclose", None)
    if close is not None:
        result = close()
        if inspect.isawaitable(result):
            await result


def clone(event: Any) -> Any:
    return copy.deepcopy(event)


# ---------------------------------------------------------------------------
# Attribute access on wrapped clients
# ---------------------------------------------------------------------------


class Forwarding:
    """Forwards known-harmless attributes of the wrapped object.

    An SDK gains new ways to generate text all the time. Forwarding whatever
    isn't recognised would silently bypass the policy, so anything not listed
    in ``_forward`` is refused with a pointer to ``client.unguarded``.
    """

    _raw: Any
    _forward: frozenset[str] = frozenset()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._forward:
            return getattr(self._raw, name)
        raise AttributeError(
            f"soweak does not guard {name!r} on {type(self).__name__}; "
            f"use client.unguarded to call the SDK without a policy"
        )
