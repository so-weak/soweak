"""Pipeline: executes a Policy against a Payload at a boundary.

Two execution surfaces:

* :class:`Pipeline` — synchronous, the v3.0 default. ``run`` /
  ``check_input`` / ``check_output`` / ``check_retrieval`` /
  ``check_tool_call``.
* :class:`Pipeline.arun` and ``acheck_*`` — async variants for use inside
  ``asyncio`` event loops; built on each Detector's ``ainspect`` and each
  Enforcer's ``adecide``, both of which default to the sync impl so existing
  detectors keep working.
* :class:`StreamingPipeline` — guards an async iterator of text chunks
  (e.g. an LLM streaming response) and raises
  :class:`~soweak.adapters.errors.SecurityError` the moment any rule on
  :attr:`Boundary.STREAM` blocks.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass, replace
from typing import Any

from soweak.core.audit import AuditEvent, AuditLog
from soweak.core.content import join_documents, render_tool_call
from soweak.core.detector import Signal
from soweak.core.enforcer import Action, Decision
from soweak.core.policy import Policy
from soweak.core.types import Boundary, Context, Payload

#: Weakest to strongest. A pipeline run reports the strongest action any rule took.
_ACTION_RANK: dict[Action, int] = {
    Action.ALLOW: 0,
    Action.WARN: 1,
    Action.TRANSFORM: 2,
    Action.REDACT: 3,
    Action.REQUIRE_APPROVAL: 4,
    Action.BLOCK: 5,
}


def _combine(payload: Payload, decisions: list[Decision], signals: list[Signal]) -> Decision:
    """Merge per-rule decisions into one that reports the strongest action.

    Taking the last rule's decision instead would let a trailing log-only rule
    turn an earlier REDACT or REQUIRE_APPROVAL into ALLOW.
    """
    if not decisions:
        return Decision.allow(payload)
    action = max((d.action for d in decisions), key=_ACTION_RANK.__getitem__)
    deciding = [d for d in decisions if d.action is action]
    metadata: dict[str, Any] = {}
    for d in decisions:
        metadata.update(d.metadata)
    for d in deciding:
        metadata.update(d.metadata)
    return Decision(
        action=action,
        payload=payload,
        signals=list(signals),
        reason="; ".join(d.reason for d in deciding if d.reason),
        metadata=metadata,
    )


@dataclass
class Pipeline:
    """Run a Policy against payloads at one or more boundaries.

    A Pipeline is stateless apart from its policy and audit sink. Construct
    once at app startup, then call ``check_*`` helpers (or the lower-level
    ``run``) from anywhere in your code.

    ``on_error`` decides what happens when a detector or enforcer raises:
    ``"raise"`` (default) propagates the exception, ``"block"`` returns a BLOCK
    decision. Both are audited as a BLOCK; an error never becomes an ALLOW.
    """

    policy: Policy
    audit: AuditLog | None = None
    on_error: str = "raise"

    def __post_init__(self) -> None:
        if self.on_error not in ("raise", "block"):
            raise ValueError(f"on_error must be 'raise' or 'block', got {self.on_error!r}")

    def run(self, payload: Payload, ctx: Context | None = None) -> Decision:
        """Execute all rules attached to this payload's boundary.

        Rules are executed in declaration order. Each rule's enforcer receives
        only that rule's signals; if any rule blocks, the pipeline
        short-circuits. The returned Decision carries the strongest action any
        rule took, the final payload, and the signals from every rule that ran.
        """
        ctx = ctx or Context()
        boundary = payload.boundary  # capture before enforcers mutate payload
        signals: list[Signal] = []
        decisions: list[Decision] = []

        for rule in self.policy.for_boundary(boundary):
            stage = f"rule {rule.name!r}"
            try:
                rule_signals: list[Signal] = []
                for det in rule.detectors:
                    stage = f"detector {det.name!r}"
                    rule_signals.extend(det.inspect(payload, ctx))
                stage = f"enforcer {rule.enforcer.name!r}"
                decision = rule.enforcer.decide(payload, rule_signals, ctx)
            except Exception as e:
                failed = _failure(payload, signals, stage, e)
                self._emit(ctx, boundary, signals, failed)
                if self.on_error == "raise":
                    raise
                return failed
            signals.extend(rule_signals)
            payload = decision.payload  # allow redact/transform to carry forward
            decisions.append(decision)
            if decision.action is Action.BLOCK:
                break

        final = _combine(payload, decisions, signals)
        self._emit(ctx, boundary, signals, final)
        return final

    # ----- async surface -----------------------------------------------------

    async def arun(self, payload: Payload, ctx: Context | None = None) -> Decision:
        """Async variant of :meth:`run`.

        Awaits each detector's ``ainspect`` and each enforcer's ``adecide``;
        both default to the sync impl, so a Pipeline composed entirely of
        sync detectors works unchanged. Audit records are written through
        :meth:`AuditLog.arecord` so blocking sinks don't stall the event loop.
        """
        ctx = ctx or Context()
        boundary = payload.boundary  # capture before enforcers mutate payload
        signals: list[Signal] = []
        decisions: list[Decision] = []

        for rule in self.policy.for_boundary(boundary):
            stage = f"rule {rule.name!r}"
            try:
                rule_signals: list[Signal] = []
                for det in rule.detectors:
                    stage = f"detector {det.name!r}"
                    rule_signals.extend(await det.ainspect(payload, ctx))
                stage = f"enforcer {rule.enforcer.name!r}"
                decision = await rule.enforcer.adecide(payload, rule_signals, ctx)
            except Exception as e:
                failed = _failure(payload, signals, stage, e)
                await self._aemit(ctx, boundary, signals, failed)
                if self.on_error == "raise":
                    raise
                return failed
            signals.extend(rule_signals)
            payload = decision.payload
            decisions.append(decision)
            if decision.action is Action.BLOCK:
                break

        final = _combine(payload, decisions, signals)
        await self._aemit(ctx, boundary, signals, final)
        return final

    async def acheck_input(
        self, text: str, ctx: Context | None = None, **metadata: Any
    ) -> Decision:
        return await self.arun(Payload(Boundary.INPUT, text=text, metadata=metadata), ctx)

    async def acheck_output(
        self, text: str, ctx: Context | None = None, **metadata: Any
    ) -> Decision:
        return await self.arun(Payload(Boundary.OUTPUT, text=text, metadata=metadata), ctx)

    async def acheck_retrieval(
        self,
        documents: Iterable[Any],
        ctx: Context | None = None,
        **metadata: Any,
    ) -> Decision:
        docs = list(documents)
        return await self.arun(
            Payload(Boundary.RETRIEVAL, text=join_documents(docs), raw=docs, metadata=metadata),
            ctx,
        )

    async def acheck_tool_call(
        self,
        tool: str,
        arguments: dict[str, Any],
        ctx: Context | None = None,
        **metadata: Any,
    ) -> Decision:
        text = render_tool_call(tool, arguments)
        return await self.arun(
            Payload(
                Boundary.TOOL_CALL,
                text=text,
                raw={"tool": tool, "arguments": arguments},
                metadata=metadata,
            ),
            ctx,
        )

    # ----- ergonomic helpers -------------------------------------------------

    def check_input(self, text: str, ctx: Context | None = None, **metadata: Any) -> Decision:
        return self.run(Payload(Boundary.INPUT, text=text, metadata=metadata), ctx)

    def check_output(self, text: str, ctx: Context | None = None, **metadata: Any) -> Decision:
        return self.run(Payload(Boundary.OUTPUT, text=text, metadata=metadata), ctx)

    def check_retrieval(
        self,
        documents: Iterable[Any],
        ctx: Context | None = None,
        **metadata: Any,
    ) -> Decision:
        docs = list(documents)
        return self.run(
            Payload(
                Boundary.RETRIEVAL,
                text=join_documents(docs),
                raw=docs,
                metadata=metadata,
            ),
            ctx,
        )

    def check_tool_call(
        self,
        tool: str,
        arguments: dict[str, Any],
        ctx: Context | None = None,
        **metadata: Any,
    ) -> Decision:
        text = render_tool_call(tool, arguments)
        return self.run(
            Payload(
                Boundary.TOOL_CALL,
                text=text,
                raw={"tool": tool, "arguments": arguments},
                metadata=metadata,
            ),
            ctx,
        )

    # ----- internals ---------------------------------------------------------

    def _emit(
        self,
        ctx: Context,
        boundary: Boundary,
        signals: list[Signal],
        decision: Decision,
    ) -> None:
        if self.audit is None:
            return
        self.audit.record(
            AuditEvent(
                request_id=ctx.request_id,
                boundary=boundary,
                signals=list(signals),
                decision=decision,
                user_id=ctx.user_id,
                tenant_id=ctx.tenant_id,
                session_id=ctx.session_id,
            )
        )

    async def _aemit(
        self,
        ctx: Context,
        boundary: Boundary,
        signals: list[Signal],
        decision: Decision,
    ) -> None:
        if self.audit is None:
            return
        await self.audit.arecord(
            AuditEvent(
                request_id=ctx.request_id,
                boundary=boundary,
                signals=list(signals),
                decision=decision,
                user_id=ctx.user_id,
                tenant_id=ctx.tenant_id,
                session_id=ctx.session_id,
            )
        )


def _failure(payload: Payload, signals: list[Signal], stage: str, error: Exception) -> Decision:
    # Only the exception type: its message may quote the payload.
    return Decision.block(payload, signals, reason=f"{stage} failed: {type(error).__name__}")


# ---------------------------------------------------------------------------
# StreamingPipeline
# ---------------------------------------------------------------------------


#: Already-released characters an intermediate stream scan looks back over.
_STREAM_CONTEXT = 2000

#: Longest unbroken token a guarded stream keeps back until it is complete.
_MAX_HELD_TOKEN = 4096


def _token_start(text: str, at: int) -> int:
    """Move ``at`` back to the start of the unbroken token it cuts through.

    Keys and tokens contain no spaces, so this keeps a long one (a JWT, say)
    together until it is complete. Only ASCII counts: scripts that are written
    without spaces must keep flowing.
    """
    start = at
    while start > 0 and at - start < _MAX_HELD_TOKEN and "!" <= text[start - 1] <= "~":
        start -= 1
    return at if at - start == _MAX_HELD_TOKEN else start


class _StreamBuffer:
    """Tracks what a guarded stream has received, scanned and released.

    Intermediate scans cover a trailing window, so the cost of a long stream
    stays linear. The closing scan covers the complete text.
    """

    def __init__(self, scan_every: int, holdback: int) -> None:
        self._scan_every = scan_every
        self._holdback = holdback
        self._received: list[str] = []
        self._sent: list[str] = []
        self._window = ""  # trailing part of the received text
        self._window_sent = ""  # what has been released of the scanned window
        self._unscanned = 0

    def add(self, chunk: str) -> str | None:
        """Buffer ``chunk``; return the text to scan if a scan is now due."""
        self._received.append(chunk)
        self._window += chunk
        self._unscanned += len(chunk)
        return self._window if self._unscanned >= self._scan_every else None

    def complete(self) -> str:
        """Everything received, for the closing scan."""
        return "".join(self._received)

    def accept(self, decision: Decision, final: bool = False) -> str:
        """Return the newly releasable text, or raise if the stream must stop."""
        from soweak.adapters.errors import SecurityError

        if not decision.allowed:
            raise SecurityError(decision)
        text = decision.payload.text
        sent = "".join(self._sent) if final else self._window_sent
        if not text.startswith(sent):
            # The policy rewrote text the consumer already has; it can't be
            # taken back, so stop rather than pretend it was redacted.
            raise SecurityError(
                replace(
                    decision,
                    action=Action.BLOCK,
                    reason="a match reached text that was already released; "
                    "increase holdback_chars",
                )
            )
        end = len(text)
        if not final:
            end = max(len(sent), _token_start(text, max(end - self._holdback, 0)))
        out = text[len(sent) : end]
        self._sent.append(out)
        if not final:
            self._window_sent = text[:end]
            self._unscanned = 0
            self._trim(text, held=len(text) - end)
        return out

    def _trim(self, text: str, held: int) -> None:
        """Drop the start of the window once enough of its tail is unmodified."""
        size = held + 2 * _STREAM_CONTEXT
        tail = self._window[-size:]
        if len(self._window) <= size or tail != text[-size:]:
            return
        # Cut at whitespace so the window never starts in the middle of a token.
        cut = tail.find(" ", 0, _STREAM_CONTEXT) + 1
        self._window = tail[cut:]
        self._window_sent = tail[cut : size - held]


@dataclass
class StreamingPipeline:
    """Guard a stream of text chunks (e.g. an LLM streaming response).

    Runs the wrapped :class:`Pipeline`'s :attr:`Boundary.STREAM` rules over the
    text received so far, every ``scan_every_chars`` new characters and once
    more when the stream ends. If the policy has no STREAM rules, its
    :attr:`Boundary.OUTPUT` rules are used instead.

    Text is released only after it has been scanned, and the last
    ``holdback_chars`` characters are kept back until more text arrives, so a
    secret split across chunks is caught before any of it is shown. A longer key
    or token is kept back whole, because it has no spaces in it. Redactions
    and transforms are applied to the released text. Chunk boundaries are
    therefore not preserved.

    Scans before the end of the stream carry ``partial=True`` in the payload
    metadata, for detectors that only make sense on a complete response.

    On a BLOCK (or REQUIRE_APPROVAL) decision, the guard raises
    :class:`soweak.adapters.errors.SecurityError` and stops consuming the
    source. The exception carries the offending Decision.

    Example::

        stream = StreamingPipeline(my_pipeline, scan_every_chars=200)

        async def safe_stream():
            async for text in stream.guard(llm.astream(prompt), ctx):
                yield text
    """

    pipeline: Pipeline
    scan_every_chars: int = 200
    boundary: Boundary = Boundary.STREAM
    holdback_chars: int = 100

    def __post_init__(self) -> None:
        if self.scan_every_chars < 1:
            raise ValueError("scan_every_chars must be positive")
        if self.holdback_chars < 0:
            raise ValueError("holdback_chars must not be negative")

    def _active_boundary(self) -> Boundary | None:
        """The boundary whose rules apply, or None when there are no rules."""
        for boundary in (self.boundary, Boundary.OUTPUT):
            if self.pipeline.policy.for_boundary(boundary):
                return boundary
        return None

    async def guard(
        self,
        chunks: AsyncIterator[str],
        ctx: Context | None = None,
    ) -> AsyncIterator[str]:
        """Yield scanned text from an async stream. Raises ``SecurityError`` on block."""
        ctx = ctx or Context()
        boundary = self._active_boundary()
        buffer = _StreamBuffer(self.scan_every_chars, self.holdback_chars)
        try:
            async for chunk in chunks:
                if not chunk:
                    continue
                if boundary is None:
                    yield chunk
                    continue
                due = buffer.add(chunk)
                if due is not None:
                    decision = await self.pipeline.arun(_partial(boundary, due), ctx)
                    if out := buffer.accept(decision):
                        yield out
            if boundary is not None and (rest := buffer.complete()):
                decision = await self.pipeline.arun(Payload(boundary, text=rest), ctx)
                if out := buffer.accept(decision, final=True):
                    yield out
        finally:
            aclose = getattr(chunks, "aclose", None)
            if aclose is not None:
                await aclose()

    def guard_sync(self, chunks: Iterator[str], ctx: Context | None = None) -> Iterator[str]:
        """Synchronous variant of :meth:`guard`."""
        ctx = ctx or Context()
        boundary = self._active_boundary()
        buffer = _StreamBuffer(self.scan_every_chars, self.holdback_chars)
        try:
            for chunk in chunks:
                if not chunk:
                    continue
                if boundary is None:
                    yield chunk
                    continue
                due = buffer.add(chunk)
                if due is not None:
                    decision = self.pipeline.run(_partial(boundary, due), ctx)
                    if out := buffer.accept(decision):
                        yield out
            if boundary is not None and (rest := buffer.complete()):
                decision = self.pipeline.run(Payload(boundary, text=rest), ctx)
                if out := buffer.accept(decision, final=True):
                    yield out
        finally:
            close = getattr(chunks, "close", None)
            if close is not None:
                close()


def _partial(boundary: Boundary, text: str) -> Payload:
    return Payload(boundary, text=text, metadata={"partial": True})
