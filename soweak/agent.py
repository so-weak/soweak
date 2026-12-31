"""LLM06 — Excessive Agency: tool authorization framework.

The framework couples three things to every tool call:

1. **Scopes**: the tool requires certain capability scopes; the caller's
   :class:`Context` must grant them via ``ctx.metadata["granted_scopes"]``.
2. **Approval**: optionally requires a human approval handler to return
   ``True`` before the underlying function runs. Any other value denies.
3. **Rate limit**: an in-process per-(tool, user) token bucket capping
   invocations per 60-second window.

Wrap tool functions with :func:`guarded_tool`. At the call site, set the
active context with :func:`authorize`. Tools called outside an
``authorize`` block raise :class:`PermissionError`.

Example::

    from soweak.agent import guarded_tool, authorize
    from soweak import Context

    @guarded_tool(scopes=["email:send"], approval="human", rate_limit_per_minute=5,
                  approval_handler=lambda call: input(f"Approve {call.tool}? [y/N] ") == "y")
    def send_email(to: str, subject: str, body: str) -> None:
        ...

    ctx = Context(user_id="alice",
                  metadata={"granted_scopes": frozenset({"email:send"})})
    with authorize(ctx):
        send_email("user@example.com", "hi", "hi")

``async def`` tools work the same way, and may use an ``async def`` handler.
"""

from __future__ import annotations

import contextvars
import copy
import functools
import inspect
import sys
import time
from collections.abc import Awaitable, Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

from soweak.core.types import Context
from soweak.storage import IN_MEMORY_STORES, InMemoryWindowStore, WindowStore

# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


class ApprovalRequired(PermissionError):
    """Raised when a guarded tool requires human approval and the handler
    rejected (or denied by default)."""


@dataclass(frozen=True)
class ToolCall:
    """The intent record an approval handler receives before the tool runs.

    ``arguments`` is a copy: changing it doesn't change the call.
    """

    tool: str
    arguments: dict[str, Any]
    scopes: tuple[str, ...]
    user_id: str | None
    tenant_id: str | None


@dataclass(frozen=True)
class ToolCallEvent:
    """Audit record of a single guarded-tool invocation attempt."""

    timestamp: datetime
    tool: str
    arguments: dict[str, Any]
    scopes: tuple[str, ...]
    #: "allowed", "denied_scope", "denied_rate" or "denied_approval"; from
    #: :func:`soweak.flow.flow_tool` also "approved_flow" or "denied_flow".
    decision: str
    user_id: str | None
    tenant_id: str | None
    reason: str = ""


class ApprovalHandler(Protocol):
    """Decide whether to approve a tool call awaiting human review.

    Only ``True`` approves. The handler may be ``async def`` if the tool is.
    """

    def __call__(self, call: ToolCall) -> bool | Awaitable[bool]: ...


def _deny_all(call: ToolCall) -> bool:
    return False


# ---------------------------------------------------------------------------
# Authorization context
# ---------------------------------------------------------------------------


_current_ctx: contextvars.ContextVar[Context | None] = contextvars.ContextVar(
    "soweak_authorize_ctx", default=None
)

#: Well-known key on ``Context.metadata`` for an optional ``ToolCallEvent``
#: callback. If present, every guarded-tool invocation emits an event.
TOOL_AUDIT_KEY = "tool_audit_callback"

#: Well-known key on ``Context.metadata`` whose value is the
#: ``frozenset[str]`` of scopes granted to this context.
GRANTED_SCOPES_KEY = "granted_scopes"


@contextmanager
def authorize(ctx: Context) -> Iterator[Context]:
    """Set the active :class:`Context` for guarded-tool calls inside this block.

    Uses :mod:`contextvars`: asyncio tasks and :func:`asyncio.to_thread` calls
    started inside the block inherit the context. Plain threads, thread pools
    and ``loop.run_in_executor`` don't, so a guarded tool called there is
    denied. Hand them the context explicitly::

        with authorize(ctx):
            pool.submit(contextvars.copy_context().run, send_email, to, subject)
    """
    token = _current_ctx.set(ctx)
    try:
        yield ctx
    finally:
        _current_ctx.reset(token)


def current_context() -> Context | None:
    """Return the currently authorized context, or ``None`` if not in an
    :func:`authorize` block."""
    return _current_ctx.get()


# ---------------------------------------------------------------------------
# Rate limiting (in-process, per-tool per-user)
# ---------------------------------------------------------------------------


class _ToolRateLimiter:
    """Per-(tool, user) sliding-window limiter backed by a
    :class:`~soweak.storage.WindowStore`. Defaults to in-process; pass a
    persistent / multi-host store for shared limits."""

    def __init__(
        self,
        limit_per_minute: int,
        store: WindowStore | None = None,
        window_seconds: float = 60.0,
    ) -> None:
        if limit_per_minute <= 0:
            raise ValueError("rate limit must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.limit = limit_per_minute
        self._store: WindowStore = store or InMemoryWindowStore()
        self._window = window_seconds

    @property
    def store(self) -> WindowStore:
        return self._store

    def _key(self, tool: str, user: str) -> str:
        return f"tool:{tool}:user:{user}"

    def allow(self, tool: str, user: str) -> bool:
        now = time.time()
        key = self._key(tool, user)
        if self._store.count(key, now, self._window) >= self.limit:
            return False
        count = self._store.record(key, now, self._window)
        return count <= self.limit


# ---------------------------------------------------------------------------
# The decorator
# ---------------------------------------------------------------------------


def _scope_set(scopes: str | Iterable[str]) -> frozenset[str]:
    return frozenset([scopes] if isinstance(scopes, str) else scopes)


def _snapshot(value: Any) -> Any:
    """Copy ``value`` deeply, sharing only the leaves that can't be copied."""
    try:
        return copy.deepcopy(value)
    except Exception:
        if isinstance(value, dict):
            return {k: _snapshot(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            items = [_snapshot(v) for v in value]
            return items if isinstance(value, list) else tuple(items)
        return value


def _mark_coroutine_function(fn: Callable[..., Any]) -> None:
    if sys.version_info >= (3, 12):
        inspect.markcoroutinefunction(fn)
    else:
        import asyncio

        # Recognised by asyncio.iscoroutinefunction; inspect has no hook before 3.12.
        fn._is_coroutine = asyncio.coroutines._is_coroutine  # type: ignore[attr-defined]


def guarded_tool(
    scopes: str | Iterable[str] = (),
    approval: str = "auto",
    rate_limit_per_minute: int | None = None,
    approval_handler: ApprovalHandler | None = None,
    rate_limit_store: WindowStore | None = None,
    rate_limit_window_seconds: float = 60.0,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that wraps a tool function with authorization, rate limiting
    and human-in-the-loop approval.

    Parameters:
      scopes: capability scopes the caller's context must grant. A bare
        string is one scope.
      approval: ``"auto"`` (default — no human check) or ``"human"``.
      rate_limit_per_minute: optional max invocations per (tool, user) per
        rolling 60 second window.
      approval_handler: callable invoked when ``approval="human"``. Must
        return ``True`` to permit the call; any other value denies. May be
        ``async def`` when the tool is. Defaults to a deny-all handler.
      rate_limit_store: optional :class:`~soweak.storage.WindowStore` backing
        the rate limiter. Defaults to in-process; supply a SQLite or Redis
        store to share state across replicas.
      rate_limit_window_seconds: limiter window length. Default 60 seconds.

    Raises:
      PermissionError: when the active context lacks required scopes, is
        absent, or the rate limit is exceeded.
      ApprovalRequired: when ``approval="human"`` and the handler returns
        anything but ``True``.
      TypeError: when a tool that isn't async has an async approval handler.

    Async tools use the context active when they are called, and raise these
    errors when awaited.
    """
    required = _scope_set(scopes)
    if approval not in ("auto", "human"):
        raise ValueError("approval must be 'auto' or 'human'")
    limiter = (
        _ToolRateLimiter(
            rate_limit_per_minute,
            store=rate_limit_store,
            window_seconds=rate_limit_window_seconds,
        )
        if rate_limit_per_minute
        else None
    )
    handler: ApprovalHandler = approval_handler or _deny_all

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        def audit(ctx: Context | None, args: Any, kwargs: Any, decision: str, reason: str) -> None:
            _emit(ctx, fn, args, kwargs, decision, required, reason)

        def check_scopes(ctx: Context | None, args: Any, kwargs: Any) -> Context:
            if ctx is None:
                raise PermissionError(f"tool {fn.__name__} called outside an authorize() block")
            missing = required - _scope_set(ctx.metadata.get(GRANTED_SCOPES_KEY, ()))
            if missing:
                audit(ctx, args, kwargs, "denied_scope", f"missing scopes: {sorted(missing)}")
                raise PermissionError(
                    f"tool {fn.__name__} requires {sorted(required)}; missing {sorted(missing)}"
                )
            return ctx

        def check_rate(allowed: bool, ctx: Context, args: Any, kwargs: Any) -> None:
            if limiter is not None and not allowed:
                user = ctx.user_id or "anonymous"
                reason = f"rate limit {limiter.limit}/min exceeded for user={user}"
                audit(ctx, args, kwargs, "denied_rate", reason)
                raise PermissionError(reason)

        def ask(ctx: Context, args: Any, kwargs: Any) -> Any:
            return handler(
                ToolCall(
                    tool=fn.__name__,
                    arguments=_snapshot({"args": args, "kwargs": kwargs}),
                    scopes=tuple(sorted(required)),
                    user_id=ctx.user_id,
                    tenant_id=ctx.tenant_id,
                )
            )

        def check_verdict(verdict: Any, ctx: Context, args: Any, kwargs: Any) -> None:
            # Identity, not truthiness: "no" and un-awaited coroutines are truthy.
            if verdict is not True:
                audit(ctx, args, kwargs, "denied_approval", "approval rejected")
                raise ApprovalRequired(f"tool {fn.__name__} requires human approval")

        def handler_failed(e: BaseException, ctx: Context, args: Any, kwargs: Any) -> None:
            audit(ctx, args, kwargs, "denied_approval", f"handler raised {type(e).__name__}")

        async def run_async(ctx: Context | None, args: Any, kwargs: Any) -> Any:
            ctx = check_scopes(ctx, args, kwargs)
            if limiter is not None:
                user = ctx.user_id or "anonymous"
                if isinstance(limiter.store, IN_MEMORY_STORES):
                    allowed = limiter.allow(fn.__name__, user)
                else:
                    import asyncio

                    allowed = await asyncio.to_thread(limiter.allow, fn.__name__, user)
                check_rate(allowed, ctx, args, kwargs)
            if approval == "human":
                try:
                    verdict = ask(ctx, args, kwargs)
                    if inspect.isawaitable(verdict):
                        verdict = await verdict
                except BaseException as e:
                    handler_failed(e, ctx, args, kwargs)
                    raise
                check_verdict(verdict, ctx, args, kwargs)
            audit(ctx, args, kwargs, "allowed", "")
            with authorize(ctx):
                return await fn(*args, **kwargs)

        def run_sync(ctx: Context | None, args: Any, kwargs: Any) -> Any:
            ctx = check_scopes(ctx, args, kwargs)
            if limiter is not None:
                user = ctx.user_id or "anonymous"
                check_rate(limiter.allow(fn.__name__, user), ctx, args, kwargs)
            if approval == "human":
                try:
                    verdict = ask(ctx, args, kwargs)
                    if inspect.isawaitable(verdict):
                        if inspect.iscoroutine(verdict):
                            verdict.close()
                        raise TypeError(
                            f"tool {fn.__name__} is not async, so its approval_handler can't be: "
                            "the approval would never be awaited"
                        )
                except BaseException as e:
                    handler_failed(e, ctx, args, kwargs)
                    raise
                check_verdict(verdict, ctx, args, kwargs)
            audit(ctx, args, kwargs, "allowed", "")
            return fn(*args, **kwargs)

        is_async = inspect.iscoroutinefunction(fn)
        run = run_async if is_async else run_sync

        # Not ``async def`` for async tools: its body would only start at the
        # first await, too late to see the context the tool was called in.
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return run(current_context(), args, kwargs)

        if is_async:
            _mark_coroutine_function(wrapper)
        wrapper.__soweak_guarded__ = True  # type: ignore[attr-defined]
        wrapper.__soweak_scopes__ = required  # type: ignore[attr-defined]
        return wrapper

    return decorator


def _emit(
    ctx: Context | None,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    decision: str,
    scopes: frozenset[str],
    reason: str,
) -> None:
    if ctx is None:
        return
    callback = ctx.metadata.get(TOOL_AUDIT_KEY)
    if not callable(callback):
        return
    event = ToolCallEvent(
        timestamp=datetime.now(timezone.utc),
        tool=fn.__name__,
        arguments={"args": args, "kwargs": kwargs},
        scopes=tuple(sorted(scopes)),
        decision=decision,
        user_id=ctx.user_id,
        tenant_id=ctx.tenant_id,
        reason=reason,
    )
    callback(event)


__all__ = [
    "ApprovalHandler",
    "ApprovalRequired",
    "GRANTED_SCOPES_KEY",
    "TOOL_AUDIT_KEY",
    "ToolCall",
    "ToolCallEvent",
    "authorize",
    "current_context",
    "guarded_tool",
]
