"""Limits on an agent: tool arguments, steps, and the kill switch."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal

import pytest

from soweak import (
    Action,
    BlockEnforcer,
    Boundary,
    Context,
    Decision,
    Enforcer,
    InMemoryAuditLog,
    Payload,
    Pipeline,
    PolicyBuilder,
    RedactEnforcer,
    SecurityError,
    StreamingPipeline,
    authorize,
    guarded_tool,
    load_policy,
)
from soweak.adapters._guard import Guard, tool_call
from soweak.agent import GRANTED_SCOPES_KEY
from soweak.config import from_spec
from soweak.detectors import CanaryDetector
from soweak.limits import (
    AGENT_ID_KEY,
    AGENT_RUN_KEY,
    AgentRun,
    KillSwitch,
    KillSwitchEnforcer,
    StepLimit,
    ToolRule,
    ToolRuleDetector,
    kill_switch_from_spec,
    pipeline_tool,
    tool_rules_from_spec,
)
from soweak.mcp import McpGuard
from soweak.storage import (
    CounterStore,
    InMemoryCounterStore,
    SqliteCounterStore,
    SqliteWindowStore,
    WindowStore,
)

REFUND = ToolRule("refund", {"amount": {"max": 100}, "currency": {"one_of": ["USD"]}})
GOOD = {"amount": 100, "currency": "USD"}


def rules(*rules, **options):
    detector = ToolRuleDetector(rules, **options)
    return Pipeline(
        PolicyBuilder().on_tool_call().detect(detector).enforce(BlockEnforcer()).build()
    )


def allowed(rule, arguments, **options):
    ctx = Context(session_id="s")
    return not rules(rule, **options).check_tool_call(rule.tool, arguments, ctx).blocked


# --- tool rules: numbers -----------------------------------------------------


@pytest.mark.parametrize("amount", [0, 1, 100, 99.99, 100.0, Decimal("100.00")])
def test_an_amount_within_the_limit(amount):
    assert allowed(REFUND, {**GOOD, "amount": amount})


@pytest.mark.parametrize(
    "amount",
    [
        101,
        100.00000000000001,
        Decimal("100.01"),
        10**400,
        -1,
        -0.01,
        -(10**400),
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        "100",
        "1",
        True,
        False,
        None,
        [100],
        {"value": 100},
        1j,
        b"1",
    ],
)
def test_an_amount_that_is_not_within_the_limit(amount):
    assert not allowed(REFUND, {**GOOD, "amount": amount})


def test_a_minimum():
    rule = ToolRule("t", {"x": {"min": -5, "max": 5}})
    assert allowed(rule, {"x": -5})
    assert not allowed(rule, {"x": -5.01})
    assert allowed(ToolRule("t", {"x": {"min": 1}}), {"x": 10**30})
    assert not allowed(ToolRule("t", {"x": {"min": 1}}), {"x": float("inf")})


# --- tool rules: other values --------------------------------------------------


@pytest.mark.parametrize("currency", ["EUR", "usd", "USD ", "ＵＳＤ", "", None, ["USD"], b"USD"])
def test_only_the_listed_values(currency):
    assert not allowed(REFUND, {**GOOD, "currency": currency})


def test_listed_values_are_compared_with_their_type():
    rule = ToolRule("t", {"x": {"one_of": [1, 0, None]}})
    assert allowed(rule, {"x": 1.0})  # Gemini sends every number as a float
    assert allowed(rule, {"x": None})
    for value in (True, False, "1", "0", ""):
        assert not allowed(rule, {"x": value})
    assert not allowed(ToolRule("t", {"x": {"one_of": [True]}}), {"x": 1})
    assert allowed(ToolRule("t", {"x": {"one_of": [True]}}), {"x": True})


def test_a_pattern_has_to_match_all_of_the_text():
    rule = ToolRule("t", {"id": {"matches": r"[A-Z]{2}\d{3}"}})
    assert allowed(rule, {"id": "AB123"})
    for value in ("AB123\n", "xAB123", "AB1234", "AB١٢٣", "ab123", 123, None):
        assert not allowed(rule, {"id": value})
    assert not allowed(ToolRule("t", {"id": {"matches": r"^a|b$"}}), {"id": "a; rm -rf / b"})


def test_the_length_of_text_is_limited():
    assert not allowed(ToolRule("t", {"x": {"matches": "a*"}}), {"x": "a" * 100_000})
    assert allowed(
        ToolRule("t", {"x": {"matches": "a*", "max_length": 100_000}}), {"x": "a" * 100_000}
    )
    assert not allowed(ToolRule("t", {"x": {"max_length": 3}}), {"x": "abcd"})
    assert not allowed(ToolRule("t", {"x": {"max_length": 3}}), {"x": ["a"]})


def test_a_list_of_values():
    rule = ToolRule("mail", {"to": {"matches": r"[a-z]+@example\.com", "max_items": 2}})
    assert allowed(rule, {"to": ["a@example.com", "b@example.com"]})
    assert allowed(rule, {"to": []})
    for to in (["a@example.com"] * 3, ["a@example.com", "x@evil.com"], "a@example.com", {"a": 1}):
        assert not allowed(rule, {"to": to})


# --- tool rules: paths ---------------------------------------------------------


@pytest.fixture
def data(tmp_path):
    folder = tmp_path / "data"
    (folder / "sub").mkdir(parents=True)
    (tmp_path / "data2").mkdir()
    (tmp_path / "secret").write_text("x")
    return folder


def test_a_path_has_to_stay_in_the_folder(data):
    rule = ToolRule("read", {"path": {"under": str(data)}})
    for path in (data / "a.txt", data / "sub" / "new.txt", data, f"{data}//sub/./x"):
        assert allowed(rule, {"path": str(path)}), path
    for path in (
        f"{data}/../secret",
        f"{data}/sub/../../secret",
        f"{data}/sub/../a.txt",
        f"{data}2/x",
        f"{data}\\..\\secret",
        "/etc/passwd",
        "a.txt",
        "",
        "~/a.txt",
        f"{data}/a\0.txt",
        f"{data}/\ud800",
        f"file://{data}/a.txt",
        "/" + "a/" * 100_000,
        5,
        None,
    ):
        assert not allowed(rule, {"path": path}), path


def test_a_link_out_of_the_folder_is_followed(data):
    os.symlink(data.parent, data / "up")
    os.symlink(data.parent / "secret", data / "innocent.txt")
    os.symlink("loop", data / "loop")
    rule = ToolRule("read", {"path": {"under": str(data)}})
    assert not allowed(rule, {"path": f"{data}/up/secret"})
    assert not allowed(rule, {"path": f"{data}/innocent.txt"})
    os.symlink(data, data.parent / "alias")  # the folder itself may be a link
    assert allowed(
        ToolRule("read", {"path": {"under": f"{data.parent}/alias"}}), {"path": f"{data}/a"}
    )


def test_relative_paths_for_a_tool_that_joins_them(data):
    rule = ToolRule("read", {"path": {"under": str(data), "relative": True}})
    assert allowed(rule, {"path": "sub/a.txt"})
    assert allowed(rule, {"path": str(data / "a.txt")})
    for path in ("../secret", "/etc/passwd", "~root/x", "sub/../../secret"):
        assert not allowed(rule, {"path": path})


# --- tool rules: which arguments -------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"currency": "USD"},
        {"amount": 5},
        {**GOOD, "Amount": 1000},
        {**GOOD, "amount_usd": 1000},
        {"kwargs": GOOD},
        {"_raw": json.dumps(GOOD)},
        {"arguments": GOOD},
        None,
        "amount=5",
        [GOOD],
        json.dumps(GOOD),
    ],
)
def test_arguments_that_are_missing_or_have_another_name(arguments):
    assert not allowed(REFUND, arguments)


def test_an_optional_argument_is_checked_when_it_is_there():
    rule = ToolRule("t", {"x": {"max": 5, "optional": True}, "note": {}})
    assert allowed(rule, {})
    assert allowed(rule, {"x": 5, "note": {"anything": [True]}})
    assert not allowed(rule, {"x": 6})
    assert not allowed(rule, {"x": None})


def test_other_arguments_can_be_let_through_but_not_look_alikes():
    rule = ToolRule("refund", {"amount": {"max": 100}}, other_args=True)
    assert allowed(rule, {"amount": 5, "note": "x", "tags": ["a", {"b": 1}]})
    for other in (
        {"Amount": 1000},
        {"amount ": 1000},
        {"ａｍｏｕｎｔ": 1000},
        {"a_mount": 1000},
        {"options": {"amount": 1000}},
        {"items": [{"x": {"AMOUNT": 1000}}]},
    ):
        assert not allowed(rule, {"amount": 5, **other}), other


def test_a_rule_without_arguments():
    assert allowed(ToolRule("ping"), {"anything": 1})
    assert allowed(ToolRule("ping", {}), {})
    assert not allowed(ToolRule("ping", {}), {"anything": 1})


@pytest.mark.parametrize(
    "arguments",
    [
        {"x": {"maximum": 5}},
        {"x": {"max": "100"}},
        {"x": {"max": True}},
        {"x": {"max": float("nan")}},
        {"x": {"max": -5}},
        {"x": {"min": 5, "max": 4}},
        {"x": {"one_of": "USD"}},
        {"x": {"one_of": []}},
        {"x": {"one_of": [["a"]]}},
        {"x": {"matches": "("}},
        {"x": {"matches": 5}},
        {"x": {"under": "data"}},
        {"x": {"under": 5}},
        {"x": {"max": 5, "matches": "a"}},
        {"x": {"max": 5, "one_of": [1]}},
        {"x": {"relative": True}},
        {"x": {"max": 5, "optional": "yes"}},
        {"x": {"max_length": -1}},
        {"x": {"max_items": 1.5}},
        {"x": 5},
        {1: {"max": 5}},
        ["x"],
    ],
)
def test_a_rule_that_would_not_work_is_an_error(arguments):
    with pytest.raises((TypeError, ValueError, re.error)):
        ToolRule("t", arguments)


@pytest.mark.parametrize(
    "build",
    [
        lambda: ToolRule(""),
        lambda: ToolRule("t", max_calls=-1),
        lambda: ToolRule("t", max_calls=True),
        lambda: ToolRule("t", other_args="no"),
        lambda: ToolRuleDetector([REFUND, REFUND]),
        lambda: ToolRuleDetector([{"tool": "refund"}]),
        lambda: ToolRuleDetector([REFUND], refuse_unlisted="false"),
        lambda: ToolRuleDetector([REFUND], store=InMemoryCounterStore()),
        lambda: ToolRuleDetector([REFUND], window_seconds=0),
        lambda: StepLimit(max_steps=0),
        lambda: StepLimit(max_steps="5"),
        lambda: StepLimit(max_steps=5, max_depth=-1),
        lambda: StepLimit(max_steps=5, max_repeats=0),
        lambda: StepLimit(max_steps=5, store="path"),
        lambda: KillSwitch(store="path"),
        lambda: KillSwitchEnforcer(KillSwitch(), agent=""),
        lambda: KillSwitchEnforcer(None, agent="x"),
    ],
)
def test_settings_that_would_not_work_are_errors(build):
    with pytest.raises((TypeError, ValueError)):
        build()


# --- tool rules: which tools -----------------------------------------------------


def test_tools_without_a_rule():
    assert not rules(REFUND).check_tool_call("search", {"q": "x"}).blocked
    strict = rules(REFUND, refuse_unlisted=True)
    assert strict.check_tool_call("search", {"q": "x"}).blocked
    assert not strict.check_tool_call("refund", GOOD).blocked


@pytest.mark.parametrize("name", ["Refund", "refund ", "re_fund", "ｒｅｆｕｎｄ", "refund\u200b"])
def test_a_name_that_looks_like_a_tool_with_a_rule_is_refused(name):
    assert rules(REFUND).check_tool_call(name, {"amount": 10**6}).blocked


@pytest.mark.parametrize("raw", [None, "refund", {}, {"tool": 5}, {"name": "refund"}])
def test_a_call_that_does_not_name_its_tool_is_refused(raw):
    assert rules(REFUND).run(Payload(Boundary.TOOL_CALL, raw=raw)).blocked


def test_what_the_signals_say():
    decision = rules(REFUND).check_tool_call("refund", {"amount": 123456, "note": "my secret"})
    by_argument = {s.metadata["argument"]: s for s in decision.signals}
    assert set(by_argument) == {"amount", "currency", "note"}
    for signal in decision.signals:
        assert signal.category.value == "LLM06"
        assert signal.metadata["risks"] == ("ASI02", "MCP02")
        assert signal.metadata["tool"] == "refund"
        assert "123456" not in signal.message and "my secret" not in signal.message


# --- tool rules: number of calls ---------------------------------------------------


def test_calls_are_counted_for_each_session_and_tool():
    pipeline = rules(ToolRule("a", max_calls=2), ToolRule("b", max_calls=1))

    def call(tool, session, tenant=None):
        ctx = Context(session_id=session, tenant_id=tenant)
        return not pipeline.check_tool_call(tool, {}, ctx).blocked

    assert [call("a", "1") for _ in range(4)] == [True, True, False, False]
    assert [call("b", "1") for _ in range(2)] == [True, False]
    assert call("a", "2")
    assert call("a", "1", tenant="other")


def test_calls_without_a_session_are_refused():
    decision = rules(ToolRule("a", max_calls=2)).check_tool_call("a", {}, Context())
    assert decision.blocked
    assert "session_id" in decision.signals[0].message


def test_a_refused_call_and_a_repeated_check_do_not_count():
    rule = ToolRule("a", {"x": {"max": 5}}, max_calls=1)
    pipeline, ctx = rules(rule), Context(session_id="s")
    assert pipeline.check_tool_call("a", {"x": 6}, ctx).blocked
    assert not pipeline.check_tool_call("a", {"x": 5}, ctx).blocked
    assert not pipeline.check_tool_call("a", {"x": 5}, ctx, part=1).blocked
    assert pipeline.check_tool_call("a", {"x": 6}, ctx, part=1).blocked
    assert pipeline.check_tool_call("a", {"x": 5}, ctx).blocked


def test_calls_older_than_the_window_do_not_count():
    pipeline, ctx = rules(ToolRule("a", max_calls=1), window_seconds=0.05), Context(session_id="s")
    assert not pipeline.check_tool_call("a", {}, ctx).blocked
    assert pipeline.check_tool_call("a", {}, ctx).blocked
    time.sleep(0.06)
    assert not pipeline.check_tool_call("a", {}, ctx).blocked


@pytest.mark.parametrize("persistent", [False, True])
def test_parallel_calls_do_not_pass_the_limit(persistent, tmp_path):
    store = SqliteWindowStore(tmp_path / "s.db") if persistent else None
    pipeline = rules(ToolRule("a", max_calls=10), store=store)
    start = threading.Barrier(8)

    def work():
        start.wait()
        ctx = Context(session_id="s")
        return sum(not pipeline.check_tool_call("a", {}, ctx).blocked for _ in range(10))

    with ThreadPoolExecutor(8) as pool:
        assert sum(f.result() for f in [pool.submit(work) for _ in range(8)]) <= 10


async def test_rules_in_an_async_pipeline(tmp_path):
    for store in (None, SqliteWindowStore(tmp_path / "s.db")):
        pipeline = rules(ToolRule("a", {"x": {"max": 5}}, max_calls=3), store=store)
        ctx = Context(session_id="s")
        results = await asyncio.gather(
            *(pipeline.acheck_tool_call("a", {"x": 1}, ctx) for _ in range(9))
        )
        assert sum(not r.blocked for r in results) == 3


class Broken(WindowStore, CounterStore):
    """A store whose server is gone."""

    def _fail(self, *args, **kwargs):
        raise ConnectionError("no route to the store")

    record = count = reset = add = get = _fail


def test_a_store_that_fails_lets_nothing_through():
    pipeline = rules(ToolRule("a", max_calls=3), store=Broken())
    with pytest.raises(ConnectionError):
        pipeline.check_tool_call("a", {}, Context(session_id="s"))
    pipeline.on_error = "block"
    assert pipeline.check_tool_call("a", {}, Context(session_id="s")).blocked


# --- where the calls come from -------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        '{"amount": NaN}',
        '{"amount": 1e999}',
        '{"amount": -Infinity}',
        '{"amount": 5, "\\u0061mount": 500}',
        '{"amount": 5',
        "[5]",
        "",
        "5",
        {"amount": 500},
    ],
)
def test_calls_as_the_adapters_pass_them_on(arguments):
    pipeline = rules(ToolRule("refund", {"amount": {"max": 100}}))
    with pytest.raises(SecurityError):
        Guard(pipeline).run(tool_call("refund", arguments), Context())
    assert Guard(pipeline).run(tool_call("refund", '{"amount": 5.0}'), Context())


def test_arguments_that_are_no_json():
    text = '{"amount": 500'
    optional = {"amount": {"max": 100, "optional": True}}
    with pytest.raises(SecurityError):
        Guard(rules(ToolRule("t", optional, other_args=True))).run(tool_call("t", text), Context())
    plain = rules(ToolRule("t", {"_raw": {"matches": "[a-z]+"}}))
    assert Guard(plain).run(tool_call("t", "hello"), Context()) == "hello"
    with pytest.raises(SecurityError):
        Guard(plain).run(tool_call("t", "hello; ls"), Context())


@pytest.mark.parametrize("nothing", ["", "{}", {}])
def test_a_tool_without_arguments(nothing):
    Guard(rules(ToolRule("ping", {}))).run(tool_call("ping", nothing), Context())


async def test_calls_through_an_mcp_guard():
    class Session:
        async def list_tools(self, *args, **kwargs):
            return {"tools": [{"name": "refund", "inputSchema": {}}]}

        async def call_tool(self, name, arguments):
            return {"content": [{"type": "text", "text": "done"}]}

    guard = McpGuard(Session(), rules(ToolRule("refund", {"amount": {"max": 100}})))
    await guard.list_tools()
    assert await guard.call_tool("refund", {"amount": 5})
    with pytest.raises(SecurityError):
        await guard.call_tool("refund", {"amount": 500})


# --- on functions ------------------------------------------------------------------


def test_pipeline_tool_checks_what_the_function_gets():
    ran = []

    @pipeline_tool(rules(REFUND))
    def refund(amount, currency="EUR"):
        """Pay back."""
        ran.append((amount, currency))
        return "done"

    assert refund(5, currency="USD") == "done"
    for call in (
        lambda: refund(5),
        lambda: refund(500, "USD"),
        lambda: refund(amount="5", currency="USD"),
    ):
        with pytest.raises(SecurityError):
            call()
    with pytest.raises(TypeError):
        refund()
    assert ran == [(5, "USD")]
    assert (refund.__name__, refund.__doc__) == ("refund", "Pay back.")


def test_pipeline_tool_checks_the_defaults_too():
    @pipeline_tool(rules(REFUND))
    def refund(amount=50, currency="USD"):
        return amount

    assert refund() == 50


class ChangesTheTextOnly(Enforcer):
    name = "odd"

    def decide(self, payload, signals, ctx):
        return Decision.transform(replace(payload, text="something else"))


def test_pipeline_tool_refuses_a_change_it_can_not_pass_on():
    policy = PolicyBuilder().on_tool_call().enforce(ChangesTheTextOnly()).build()
    with pytest.raises(SecurityError, match="rewrote"):
        pipeline_tool(Pipeline(policy))(lambda x: x)(1)


def test_pipeline_tool_with_guarded_tool():
    @guarded_tool(scopes=["money"])
    @pipeline_tool(rules(ToolRule("refund", {"amount": {"max": 100}}, max_calls=1)))
    def refund(amount):
        return amount

    ctx = Context(session_id="s", metadata={GRANTED_SCOPES_KEY: {"money"}})
    with authorize(ctx):
        with pytest.raises(SecurityError):
            refund(101)
        assert refund(100) == 100
        with pytest.raises(SecurityError):
            refund(100)
    with pytest.raises(PermissionError):
        refund(1)


def test_pipeline_tool_with_open_ended_arguments():
    rule = ToolRule("t", {"a": {"max": 5}, "b": {"max": 5, "optional": True}})

    @pipeline_tool(rules(rule))
    def t(a, **more):
        return a, more

    assert t(1, b=2) == (1, {"b": 2})
    for arguments in ({"b": 6}, {"c": 1}):
        with pytest.raises(SecurityError):
            t(1, **arguments)


def test_pipeline_tool_passes_on_what_the_policy_rewrote():
    secret = CanaryDetector(["s3cret-token"], boundaries=(Boundary.TOOL_CALL,))
    policy = PolicyBuilder().on_tool_call().detect(secret).enforce(RedactEnforcer("X")).build()

    @pipeline_tool(Pipeline(policy))
    def send(text, *rest, **more):
        return text, rest, more

    assert send("a s3cret-token", "b", c="s3cret-token") == ("a X", ("b",), {"c": "X"})


async def test_pipeline_tool_on_an_async_function():
    @guarded_tool()
    @pipeline_tool(rules(REFUND))
    async def refund(amount, currency):
        return amount

    with authorize(Context()):
        assert await refund(5, "USD") == 5
        with pytest.raises(SecurityError):
            await refund(500, "USD")


# --- steps ---------------------------------------------------------------------------


def steps(limit):
    return Pipeline(PolicyBuilder().on_input().enforce(limit).on_tool_call().enforce(limit).build())


def test_a_run_ends_after_its_steps():
    pipeline = steps(StepLimit(max_steps=3))
    base = Context(user_id="alice")
    ctx = StepLimit.enter(base)
    results = [pipeline.check_tool_call("t", {"i": i}, ctx).blocked for i in range(5)]
    assert results == [False, False, False, True, True]
    assert pipeline.check_input("hi", ctx).blocked
    assert not pipeline.check_input("hi", StepLimit.enter(base)).blocked  # another run
    assert ctx.user_id == "alice" and AGENT_RUN_KEY not in base.metadata


def test_a_context_that_is_in_no_run_is_refused():
    decision = steps(StepLimit(max_steps=3)).check_input("hi", Context())
    assert decision.blocked and "StepLimit.enter" in decision.reason


@pytest.mark.parametrize("run", ["r", ("r", 0), {"id": "r", "depth": 0}, 5])
def test_a_run_that_is_not_one_is_refused(run):
    ctx = Context(metadata={AGENT_RUN_KEY: run})
    assert steps(StepLimit(max_steps=3)).check_input("hi", ctx).blocked
    with pytest.raises(TypeError):
        StepLimit.enter(ctx)
    for arguments in (("", 0), ("r", -1), ("r", True), (None, 0), ("r", "0")):
        with pytest.raises(ValueError):
            AgentRun(*arguments)


def test_agents_can_not_start_agents_without_end():
    pipeline = steps(StepLimit(max_steps=100, max_depth=2))
    started = 0

    def agent(ctx):
        nonlocal started
        ctx = StepLimit.enter(ctx)
        if pipeline.check_input("go on", ctx).blocked:
            return
        started += 1
        agent(ctx)

    agent(Context())
    assert started == 3


def test_all_agents_of_a_run_share_its_steps():
    pipeline = steps(StepLimit(max_steps=10, max_depth=5))
    ctx = StepLimit.enter(Context())
    children = [StepLimit.enter(ctx) for _ in range(50)]
    assert sum(not pipeline.check_input("work", child).blocked for child in children) == 10


def test_enter_uses_the_authorized_context():
    with authorize(StepLimit.enter(Context(user_id="alice"))):
        inner = StepLimit.enter()
    assert inner.user_id == "alice" and inner.metadata[AGENT_RUN_KEY].depth == 1


def test_the_same_call_again_and_again():
    pipeline = steps(StepLimit(max_steps=100, max_repeats=2))
    ctx = StepLimit.enter(Context())
    assert [pipeline.check_tool_call("t", {"q": "a"}, ctx).blocked for _ in range(3)] == [
        False,
        False,
        True,
    ]
    assert not pipeline.check_tool_call("t", {"q": "b"}, ctx).blocked
    assert not any(pipeline.check_input("system prompt", ctx).blocked for _ in range(5))


def test_pieces_of_a_request_are_one_step():
    pipeline = steps(StepLimit(max_steps=1))
    ctx = StepLimit.enter(Context())
    assert not pipeline.check_input("a", ctx).blocked
    assert not pipeline.check_input("b", ctx, part=1).blocked
    assert not pipeline.check_input("b", ctx, partial=True).blocked
    assert pipeline.check_input("a", ctx).blocked


async def test_steps_shared_between_processes(tmp_path):
    path = tmp_path / "steps.db"
    one = steps(StepLimit(max_steps=3, store=SqliteWindowStore(path)))
    two = steps(StepLimit(max_steps=3, store=SqliteWindowStore(path)))
    ctx = StepLimit.enter(Context())
    run = ctx.metadata[AGENT_RUN_KEY]
    there = Context(metadata={AGENT_RUN_KEY: AgentRun(run.id, run.depth + 1)})
    assert not one.check_input("a", ctx).blocked
    assert not (await two.acheck_input("a", there)).blocked
    assert not one.check_input("a", ctx).blocked
    assert (await two.acheck_input("a", there)).blocked


def test_a_finished_run_is_forgotten():
    limit = StepLimit(max_steps=5, window_seconds=0.01)
    pipeline = steps(limit)
    for _ in range(300):
        pipeline.check_input("a", StepLimit.enter(Context()))
        time.sleep(0.0005)
    assert len(limit._store._timestamps) < 200


# --- the kill switch -------------------------------------------------------------------


def guarded(switch, agent="bot", policy=None, **options):
    policy = KillSwitchEnforcer(switch, agent=agent).protect(policy or PolicyBuilder().build())
    return Pipeline(policy, **options)


def is_stopped(pipeline, **context):
    agent = context.pop("agent", None)
    metadata = {AGENT_ID_KEY: agent} if agent else {}
    return pipeline.check_input("hi", Context(metadata=metadata, **context)).blocked


def test_stop_everything_and_release_it():
    switch = KillSwitch()
    pipeline = guarded(switch)
    assert not is_stopped(pipeline)
    before = time.time()
    stop = switch.stop("deletes the wrong files", by="alice")
    assert (stop.target, stop.reason, stop.by) == ("everything", "deletes the wrong files", "alice")
    assert before - 1 <= stop.at.timestamp() <= time.time() + 1
    assert is_stopped(pipeline) and is_stopped(pipeline, tenant_id="x", agent="y")
    decision = pipeline.check_input("hi")
    assert "everything" in decision.reason and "deletes the wrong files" in decision.reason
    assert decision.metadata["by"] == "alice"
    assert decision.metadata["risks"] == ("ASI08", "ASI10")
    assert switch.stopped() == stop
    assert switch.release(by="bob", everything=True)
    assert not is_stopped(pipeline) and switch.stopped() is None
    assert not switch.release(by="bob", everything=True)


def test_stop_one_agent_or_one_tenant():
    switch = KillSwitch()
    pipeline = guarded(switch)
    switch.stop("loops", by="alice", agent="researcher")
    assert is_stopped(pipeline, agent="researcher") and is_stopped(guarded(switch, "researcher"))
    assert not is_stopped(pipeline) and not is_stopped(pipeline, agent="researcher2")
    assert not is_stopped(pipeline, tenant_id="researcher")
    switch.stop("fraud", by="alice", tenant="acme")
    assert is_stopped(pipeline, tenant_id="acme") and not is_stopped(pipeline, tenant_id="acme2")
    assert switch.release(by="alice", agent="researcher")
    assert not is_stopped(pipeline, agent="researcher") and is_stopped(pipeline, tenant_id="acme")
    switch.stop("all", by="alice")
    assert switch.release(by="alice", tenant="acme")
    assert is_stopped(pipeline)


def test_the_agent_of_the_pipeline_is_always_checked():
    switch = KillSwitch()
    switch.stop("x", by="a", agent="bot")
    assert is_stopped(guarded(switch, "bot"), agent="researcher")


@pytest.mark.parametrize("name", ["Acme", " acme ", "ＡＣＭＥ", "ACME"])
def test_a_name_in_another_spelling_is_stopped_too(name):
    switch = KillSwitch()
    switch.stop("x", by="a", tenant=name)
    assert is_stopped(guarded(switch), tenant_id="acme")


def test_a_second_stop_keeps_the_first_reason():
    switch = KillSwitch()
    first = switch.stop("one", by="alice")
    assert switch.stop("two", by="bob") == first
    switch.release(by="alice", everything=True)
    assert switch.stop("three", by="bob").reason == "three"


def test_unclear_commands_are_refused():
    switch = KillSwitch()
    for arguments in (
        {},
        {"agent": None},
        {"agent": "a", "tenant": "b"},
        {"agent": "a", "everything": True},
    ):
        with pytest.raises(ValueError):
            switch.release(by="alice", **arguments)
    for arguments in ({"agent": "a", "tenant": "b"}, {"agent": ""}, {"tenant": "  "}):
        with pytest.raises(ValueError):
            switch.stop("x", by="alice", **arguments)


@pytest.mark.parametrize("text", ["Grüße \U0001f6d1", "x" * 10_000, "\0\0", "", "\ud800", 'a"]\n'])
def test_any_reason_can_be_stored(text, tmp_path):
    switch = KillSwitch(SqliteCounterStore(tmp_path / "stop.db"))
    stop = switch.stop(text, by=text)
    assert switch.stopped() == stop
    assert text.encode("utf-8", "replace").decode().startswith(stop.reason)
    assert len(stop.reason) >= min(len(text), 200)
    switch.release(by="x", everything=True)
    rows = switch._store._conn.execute("SELECT COUNT(*) FROM soweak_counters").fetchone()
    assert rows == (0,)


def test_it_is_checked_at_every_boundary():
    switch = KillSwitch()
    pipeline = guarded(switch)
    switch.stop("x", by="a")
    assert pipeline.check_input("a").blocked
    assert pipeline.check_retrieval(["a"]).blocked
    assert pipeline.check_tool_call("t", {}).blocked
    assert pipeline.check_output("a").blocked
    with pytest.raises(SecurityError):
        list(StreamingPipeline(pipeline).guard_sync(iter(["a"])))


@pytest.mark.parametrize("boundary", ["on_output", "on_stream"])
def test_protecting_a_policy_keeps_its_rules_for_streams(boundary):
    clause = getattr(PolicyBuilder(), boundary)()
    policy = clause.detect(CanaryDetector(["s3cret-token"])).enforce(BlockEnforcer()).build()
    pipeline = guarded(KillSwitch(), policy=policy)
    with pytest.raises(SecurityError):
        list(StreamingPipeline(pipeline).guard_sync(iter(["the s3cret-token is"])))


@pytest.mark.parametrize("boundary", [None, "on_output", "on_stream"])
def test_a_stop_ends_a_running_stream(boundary):
    switch, builder, closed, out = KillSwitch(), PolicyBuilder(), [], []
    if boundary:
        builder = (
            getattr(builder, boundary)()
            .detect(CanaryDetector(["zzz-zzz"]))
            .enforce(BlockEnforcer())
        )

    def endless():
        try:
            while True:
                yield "some words "
        finally:
            closed.append(True)

    stream = StreamingPipeline(guarded(switch, policy=builder.build()), scan_every_chars=50)
    with pytest.raises(SecurityError, match="stopped"):
        for text in stream.guard_sync(endless()):
            out.append(text)
            if len(out) == 3:
                switch.stop("enough", by="alice")
    assert len(out) == 3 and closed


async def test_a_stop_ends_a_running_async_stream(tmp_path):
    path, out = tmp_path / "stop.db", []

    async def endless():
        while True:
            await asyncio.sleep(0)
            yield "some words "

    stream = StreamingPipeline(guarded(KillSwitch(SqliteCounterStore(path))))
    with pytest.raises(SecurityError, match="stopped"):
        async for text in stream.guard(endless()):
            out.append(text)
            if len(out) == 3:
                KillSwitch(SqliteCounterStore(path)).stop("enough", by="alice", agent="bot")
    assert len(out) == 3


def test_a_store_that_can_not_be_read_stops_everything(tmp_path):
    decision = guarded(KillSwitch(Broken())).check_input("hi")
    assert decision.blocked and "ConnectionError" in decision.reason
    store = SqliteCounterStore(tmp_path / "stop.db")
    pipeline = guarded(KillSwitch(store))
    assert not is_stopped(pipeline)
    store.close()
    assert is_stopped(pipeline)


@pytest.mark.skipif(os.name == "nt", reason="Windows doesn't delete open files")
def test_a_store_whose_file_was_replaced_stops_everything(tmp_path):
    path = tmp_path / "stop.db"
    pipeline = guarded(KillSwitch(SqliteCounterStore(path)))
    assert not is_stopped(pipeline)
    path.unlink()
    assert is_stopped(pipeline)
    KillSwitch(SqliteCounterStore(path))
    assert is_stopped(pipeline)


class Restless(InMemoryCounterStore):
    """Breaks down after the first write."""

    def add(self, key, delta, limit=None):
        if self._values:
            raise ConnectionError
        return super().add(key, delta, limit)


def test_the_stop_holds_even_if_the_reason_could_not_be_stored():
    switch = KillSwitch(Restless())
    with pytest.raises(ConnectionError):
        switch.stop("x", by="alice")
    assert is_stopped(guarded(switch))
    assert switch.stopped().reason == "unknown"


def test_a_store_that_answers_nonsense_stops_everything():
    store = InMemoryCounterStore()
    store.get = lambda key: 1.0
    assert guarded(KillSwitch(store)).check_input("hi").blocked


def _stop_in_another_process(path):
    KillSwitch(SqliteCounterStore(path)).stop("from outside", by="ops", tenant="acme")


def test_a_stop_from_another_process(tmp_path):
    path = str(tmp_path / "stop.db")
    pipeline = guarded(KillSwitch(SqliteCounterStore(path)))
    assert not is_stopped(pipeline, tenant_id="acme")
    process = multiprocessing.get_context("spawn").Process(
        target=_stop_in_another_process, args=(path,)
    )
    process.start()
    process.join(30)
    assert process.exitcode == 0
    decision = pipeline.check_input("hi", Context(tenant_id="acme"))
    assert decision.blocked and "from outside" in decision.reason


def test_stops_and_releases_are_logged(caplog):
    switch = KillSwitch()
    switch.stop("loops", by="alice", agent="bot")
    switch.release(by="bob", agent="bot")
    messages = [r.getMessage() for r in caplog.records if r.name == "soweak.limits"]
    assert len(messages) == 2
    assert "alice" in messages[0] and "loops" in messages[0] and "bob" in messages[1]


def test_many_operators_at_once(tmp_path):
    switches = [KillSwitch(SqliteCounterStore(tmp_path / "stop.db")) for _ in range(4)]
    with ThreadPoolExecutor(4) as pool:
        for _ in range(10):
            stops = list(pool.map(lambda s: s.stop("x", by=str(id(s))), switches))
            assert len({s.at for s in stops}) == 1 and switches[0].stopped() is not None
            assert any(list(pool.map(lambda s: s.release(by="x", everything=True), switches)))
            assert switches[0].stopped() is None


def test_blocked_calls_are_audited():
    switch, audit = KillSwitch(), InMemoryAuditLog()
    switch.stop("x", by="a")
    pipeline = guarded(switch, audit=audit)
    pipeline.check_tool_call("t", {})
    assert audit.events[0].decision.action is Action.BLOCK
    assert json.loads(audit.events[0].to_json())["decision"]["metadata"]["stopped"] == "everything"


# --- in a policy file --------------------------------------------------------------------

DETECTORS = {"tool_rules": from_spec(tool_rules_from_spec)}
ENFORCERS = {"step_limit": from_spec(StepLimit), "kill_switch": from_spec(kill_switch_from_spec)}


def load(tmp_path, *rules):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"version": 1, "rules": list(rules)}))
    return Pipeline(load_policy(path, detector_registry=DETECTORS, enforcer_registry=ENFORCERS))


def tool_rules(**spec):
    detector = {"type": "tool_rules", **spec}
    return {"boundary": "tool_call", "detectors": [detector], "enforcer": {"type": "block"}}


def test_limits_in_a_policy_file(tmp_path):
    stop_file = str(tmp_path / "stop.db")
    refund = {"args": {"amount": {"max": 100}, "currency": {"one_of": ["USD"]}}, "max_calls": 1}
    pipeline = load(
        tmp_path,
        {
            "boundary": "tool_call",
            "enforcer": {"type": "kill_switch", "path": stop_file, "agent": "bot"},
        },
        {
            "boundary": "tool_call",
            "enforcer": {"type": "step_limit", "max_steps": 5, "max_depth": 1},
        },
        tool_rules(tools={"refund": refund}, refuse_unlisted=True),
    )
    ctx = StepLimit.enter(Context(session_id="s"))
    assert pipeline.check_tool_call("refund", {**GOOD, "amount": 500}, ctx).blocked
    assert pipeline.check_tool_call("other", {}, ctx).blocked
    assert not pipeline.check_tool_call("refund", GOOD, ctx).blocked
    assert pipeline.check_tool_call("refund", GOOD, ctx).blocked
    switch = KillSwitch(SqliteCounterStore(stop_file))
    switch.stop("x", by="a", agent="bot")
    assert "stopped" in pipeline.check_tool_call("refund", GOOD, ctx).reason


@pytest.mark.parametrize(
    "rule",
    [
        tool_rules(),
        tool_rules(tools=["refund"]),
        tool_rules(tools={"refund": None}),
        tool_rules(tools={"refund": {"arguments": {}}}),
        tool_rules(tools={"refund": {"args": {"amount": {"maximum": 5}}}}),
        tool_rules(tools={}, refuse_unlisted="false"),
        tool_rules(tools={}, refuse_unlistd=True),
        {"boundary": "input", "enforcer": {"type": "step_limit"}},
        {"boundary": "input", "enforcer": {"type": "step_limit", "max_steps": "5"}},
        {"boundary": "input", "enforcer": {"type": "kill_switch", "agent": "bot"}},
        {"boundary": "input", "enforcer": {"type": "kill_switch", "path": "x.db"}},
        {
            "boundary": "input",
            "enforcer": {"type": "kill_switch", "agent": "b", "path": "/no/such/x.db"},
        },
    ],
)
def test_mistakes_in_a_policy_file_are_reported(rule, tmp_path):
    with pytest.raises(ValueError, match=r"rules\[0\]"):
        load(tmp_path, rule)
