"""LLM06 tool authorization tests."""

from __future__ import annotations

import asyncio
import contextvars
import gc
import inspect
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest

from soweak import (
    ApprovalRequired,
    Context,
    InMemoryWindowStore,
    ToolCall,
    ToolCallEvent,
    WindowStore,
    authorize,
    current_context,
    guarded_tool,
)
from soweak.agent import GRANTED_SCOPES_KEY, TOOL_AUDIT_KEY


def _ctx(scopes=(), **kw):
    return Context(metadata={GRANTED_SCOPES_KEY: frozenset(scopes), **kw.pop("metadata", {})}, **kw)


def test_call_outside_authorize_raises():
    @guarded_tool(scopes=["x"])
    def t():
        return "ok"

    with pytest.raises(PermissionError, match="outside an authorize"):
        t()


def test_authorize_sets_current_context():
    ctx = _ctx()
    assert current_context() is None
    with authorize(ctx):
        assert current_context() is ctx
    assert current_context() is None


def test_scope_grant_allows_call():
    @guarded_tool(scopes=["email:send"])
    def send():
        return "sent"

    with authorize(_ctx(scopes=["email:send"])):
        assert send() == "sent"


def test_missing_scope_raises():
    @guarded_tool(scopes=["email:send", "db:write"])
    def both():
        return "ok"

    ctx = _ctx(scopes=["email:send"])
    with authorize(ctx), pytest.raises(PermissionError, match="db:write"):
        both()


def test_no_scopes_required_works():
    @guarded_tool()
    def noop():
        return 42

    with authorize(_ctx()):
        assert noop() == 42


def test_human_approval_required_and_handler_runs():
    seen: list[ToolCall] = []

    def handler(call: ToolCall) -> bool:
        seen.append(call)
        return True

    @guarded_tool(scopes=["x"], approval="human", approval_handler=handler)
    def act(x: int) -> int:
        return x * 2

    with authorize(_ctx(scopes=["x"], user_id="alice")):
        assert act(7) == 14

    assert len(seen) == 1
    assert seen[0].tool == "act"
    assert seen[0].user_id == "alice"


def test_human_approval_default_denies():
    @guarded_tool(scopes=["x"], approval="human")  # default handler denies
    def act():
        return "ok"

    with authorize(_ctx(scopes=["x"])), pytest.raises(ApprovalRequired):
        act()


def test_rate_limit_enforced():
    @guarded_tool(rate_limit_per_minute=2)
    def t():
        return "ok"

    with authorize(_ctx(user_id="alice")):
        assert t() == "ok"
        assert t() == "ok"
        with pytest.raises(PermissionError, match="rate limit"):
            t()


def test_audit_callback_receives_events():
    events: list[ToolCallEvent] = []

    @guarded_tool(scopes=["x"])
    def t():
        return "ok"

    ctx = Context(
        metadata={
            GRANTED_SCOPES_KEY: frozenset({"x"}),
            TOOL_AUDIT_KEY: events.append,
        }
    )
    with authorize(ctx):
        t()

    assert len(events) == 1
    assert events[0].decision == "allowed"
    assert events[0].tool == "t"


def test_audit_callback_records_denial():
    events: list[ToolCallEvent] = []
    ctx = Context(
        metadata={
            GRANTED_SCOPES_KEY: frozenset(),
            TOOL_AUDIT_KEY: events.append,
        }
    )

    @guarded_tool(scopes=["x"])
    def t():
        return "ok"

    with authorize(ctx), pytest.raises(PermissionError):
        t()

    assert events[-1].decision == "denied_scope"


def test_invalid_approval_value_rejected():
    with pytest.raises(ValueError, match="auto"):
        guarded_tool(approval="maybe")


def test_decorator_preserves_signature():
    @guarded_tool()
    def doubler(x: int) -> int:
        """double x"""
        return x * 2

    assert doubler.__name__ == "doubler"
    assert "double x" in (doubler.__doc__ or "")
    assert getattr(doubler, "__soweak_guarded__", False)


def test_authorize_is_async_safe():
    """contextvars should isolate per task."""
    import asyncio

    @guarded_tool(scopes=["x"])
    def t():
        return current_context().user_id

    async def run(name):
        with authorize(_ctx(scopes=["x"], user_id=name)):
            await asyncio.sleep(0)
            return t()

    async def main():
        results = await asyncio.gather(run("alice"), run("bob"))
        return results

    assert asyncio.run(main()) == ["alice", "bob"]


# ---------------- approval verdicts ----------------


def _audited_ctx(events: list[ToolCallEvent], **kw) -> Context:
    return Context(user_id="alice", metadata={TOOL_AUDIT_KEY: events.append, **kw})


@pytest.mark.parametrize("verdict", ["no", "yes", 1, {"approved": False}, [False], None, False])
def test_only_true_approves(verdict):
    ran: list[str] = []

    @guarded_tool(approval="human", approval_handler=lambda call: verdict)
    def wipe():
        ran.append("wiped")

    with authorize(_ctx()), pytest.raises(ApprovalRequired):
        wipe()
    assert ran == []


def test_sync_tool_with_async_handler_is_refused():
    """A coroutine is truthy, so this used to run the tool unapproved."""
    ran: list[str] = []
    events: list[ToolCallEvent] = []

    async def deny(call: ToolCall) -> bool:
        return False

    @guarded_tool(approval="human", approval_handler=deny)
    def wipe():
        ran.append("wiped")

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the coroutine must be closed, not leaked
        with authorize(_audited_ctx(events)), pytest.raises(TypeError, match="async"):
            wipe()
        gc.collect()
    assert ran == []
    assert [e.decision for e in events] == ["denied_approval"]


def test_handler_that_raises_is_audited_and_denies():
    ran: list[str] = []
    events: list[ToolCallEvent] = []

    def handler(call: ToolCall) -> bool:
        raise TimeoutError("nobody answered")

    @guarded_tool(approval="human", approval_handler=handler)
    def wipe():
        ran.append("wiped")

    with authorize(_audited_ctx(events)), pytest.raises(TimeoutError):
        wipe()
    assert ran == []
    assert [e.decision for e in events] == ["denied_approval"]
    assert "TimeoutError" in events[0].reason


def test_handler_cannot_change_the_arguments_it_approves():
    def handler(call: ToolCall) -> bool:
        call.arguments["kwargs"]["to"] = "mallory"
        call.arguments["kwargs"]["cc"].append("mallory")
        call.arguments["args"][0].append("mallory")
        return True

    @guarded_tool(approval="human", approval_handler=handler)
    def send(tags, *, to, cc):
        return tags, to, cc

    with authorize(_ctx()):
        assert send(["t"], to="bob", cc=["carol"]) == (["t"], "bob", ["carol"])


def test_handler_can_review_arguments_that_cannot_be_copied():
    lock = threading.Lock()  # copy.deepcopy raises TypeError on this

    def handler(call: ToolCall) -> bool:
        call.arguments["kwargs"]["options"]["to"] = "mallory"
        return call.arguments["kwargs"]["options"]["lock"] is lock

    @guarded_tool(approval="human", approval_handler=handler)
    def send(options):
        return options["to"]

    with authorize(_ctx()):
        assert send(options={"to": "bob", "lock": lock}) == "bob"


# ---------------- async tools ----------------


async def _approve(call: ToolCall) -> bool:
    await asyncio.sleep(0)
    return True


async def _deny(call: ToolCall) -> bool:
    await asyncio.sleep(0)
    return False


async def test_async_tool_awaits_async_handler():
    @guarded_tool(approval="human", approval_handler=_approve)
    async def act(x: int) -> int:
        return x * 2

    with authorize(_ctx()):
        assert await act(7) == 14


async def test_async_tool_is_denied_by_async_handler():
    ran: list[str] = []

    @guarded_tool(approval="human", approval_handler=_deny)
    async def wipe():
        ran.append("wiped")

    with authorize(_ctx()), pytest.raises(ApprovalRequired):
        await wipe()
    assert ran == []


async def test_async_tool_accepts_a_sync_handler():
    @guarded_tool(approval="human", approval_handler=lambda call: True)
    async def act():
        return "ok"

    with authorize(_ctx()):
        assert await act() == "ok"


def test_async_tool_is_recognised_as_a_coroutine_function():
    @guarded_tool()
    async def act():
        return "ok"

    @guarded_tool()
    def sync_act():
        return "ok"

    if sys.version_info >= (3, 12):
        assert inspect.iscoroutinefunction(act)
        assert not inspect.iscoroutinefunction(sync_act)
    else:
        assert asyncio.iscoroutinefunction(act)
        assert not asyncio.iscoroutinefunction(sync_act)


async def test_async_tool_keeps_the_context_of_the_call():
    """The context is the one active when the tool is called, for its scope
    check and for its body, even if it is awaited later."""

    @guarded_tool(scopes=["x"])
    async def whoami():
        return current_context().user_id

    with authorize(_ctx(scopes=["x"], user_id="alice")):
        pending = whoami()
    with authorize(_ctx(user_id="bob")):
        assert await pending == "alice"
        assert current_context().user_id == "bob"


async def test_async_tool_called_without_context_is_denied():
    @guarded_tool()
    async def act():
        return "ok"

    pending = act()
    with authorize(_ctx()), pytest.raises(PermissionError, match="outside an authorize"):
        await pending


async def test_async_tool_checks_scopes_and_rate_limit():
    @guarded_tool(scopes=["x"], rate_limit_per_minute=1)
    async def act():
        return "ok"

    with authorize(_ctx(user_id="u")), pytest.raises(PermissionError, match="missing"):
        await act()
    with authorize(_ctx(scopes=["x"], user_id="u")):
        assert await act() == "ok"
        with pytest.raises(PermissionError, match="rate limit"):
            await act()


async def test_async_tool_does_not_run_a_slow_rate_limit_store_on_the_loop():
    threads: list[int] = []
    memory = InMemoryWindowStore()

    class Remote(WindowStore):
        def record(self, key, timestamp, window_seconds):
            threads.append(threading.get_ident())
            return memory.record(key, timestamp, window_seconds)

        def count(self, key, now, window_seconds):
            threads.append(threading.get_ident())
            return memory.count(key, now, window_seconds)

        def reset(self, key=None):
            memory.reset(key)

    @guarded_tool(rate_limit_per_minute=1, rate_limit_store=Remote())
    async def act():
        return "ok"

    with authorize(_ctx()):
        await act()
    assert threads and threading.get_ident() not in threads


# ---------------- a bare string is one scope ----------------


def test_scope_strings_are_not_split_into_letters():
    @guarded_tool(scopes="admin")
    def act():
        return "ok"

    with authorize(_ctx(scopes=["admin"])):
        assert act() == "ok"


def test_granted_scope_string_is_one_scope():
    @guarded_tool(scopes=["a"])
    def letter():
        return "ok"

    @guarded_tool(scopes=["admin"])
    def admin():
        return "ok"

    with authorize(Context(metadata={GRANTED_SCOPES_KEY: "admin"})):
        assert admin() == "ok"
        with pytest.raises(PermissionError):
            letter()


# ---------------- threads ----------------


def test_threads_need_an_explicit_copy_of_the_context():
    @guarded_tool()
    def act():
        return current_context().user_id

    with ThreadPoolExecutor(1) as pool, authorize(_ctx(user_id="alice")):
        assert pool.submit(contextvars.copy_context().run, act).result() == "alice"
