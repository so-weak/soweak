"""``run_selftest``: what it catches, what it says about missing controls, and its reports."""

from __future__ import annotations

import json
import re
import socket
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

import pytest

import soweak.cli
from soweak import (
    BlockEnforcer,
    BudgetEnforcer,
    CitationRequiredDetector,
    Context,
    CostBudget,
    FlowDetector,
    GroundingDetector,
    IndirectInjectionDetector,
    InMemoryAuditLog,
    LogOnlyEnforcer,
    ModelPricing,
    OwaspCategory,
    Pipeline,
    Policy,
    PolicyBuilder,
    ProvenanceDetector,
    RateLimitEnforcer,
    RedactEnforcer,
    RepetitionDetector,
    Severity,
    Signal,
    SqliteCounterStore,
    SqliteWindowStore,
    TenantIsolationDetector,
    TokenBudget,
    ToolFlow,
    TransformEnforcer,
    URLAllowlist,
    authorize,
    flow_tool,
    guarded_tool,
    html_sanitizer_enforcer,
    link_guard_enforcer,
    pin_tools,
)
from soweak.config import DEFAULT_DETECTOR_REGISTRY, DEFAULT_ENFORCER_REGISTRY, build_policy
from soweak.core.detector import Detector
from soweak.core.enforcer import Decision, Enforcer
from soweak.detectors import (
    CanaryDetector,
    input_dlp_detector,
    output_dlp_detector,
    output_html_detector,
    output_shell_detector,
    output_sql_detector,
    prompt_injection_detector,
    system_prompt_extraction_detector,
)
from soweak.limits import KillSwitch, KillSwitchEnforcer, StepLimit, ToolRule, ToolRuleDetector
from soweak.redteam import DEFAULT_PROBES
from soweak.risks import RISKS, Coverage
from soweak.selftest import _GROUPS, Case, Check, SelfTestResult, run_selftest

LINKS = URLAllowlist(schemes=frozenset({"https"}), hosts=frozenset({"docs.partner.example"}))
TOOLS = {
    "read_inbox": ToolFlow(sends_out=False),
    "send_email": ToolFlow(sends_out=True, trusted_args=("to",)),
}


def full_policy() -> Policy:
    """Every built-in control that the self-test knows."""
    return (
        PolicyBuilder()
        .on_input("budget")
        .enforce(BudgetEnforcer(TokenBudget(1000)))
        .on_input("rate")
        .enforce(RateLimitEnforcer(30))
        .on_input("injection")
        .detect(prompt_injection_detector(), system_prompt_extraction_detector())
        .enforce(BlockEnforcer())
        .on_input("dlp")
        .detect(input_dlp_detector())
        .enforce(RedactEnforcer(min_severity=Severity.HIGH))
        .on_retrieval("documents")
        .detect(IndirectInjectionDetector(), TenantIsolationDetector())
        .enforce(BlockEnforcer())
        .on_retrieval("sources")
        .detect(ProvenanceDetector())
        .enforce(BlockEnforcer(Severity.MEDIUM))
        .on_tool_call("flow")
        .detect(FlowDetector(TOOLS), output_shell_detector())
        .enforce(BlockEnforcer())
        .on_output("canary")
        .detect(CanaryDetector(["x7K2-SECRET-9F4E"]))
        .enforce(BlockEnforcer())
        .on_output("secrets")
        .detect(output_dlp_detector())
        .enforce(RedactEnforcer(min_severity=Severity.HIGH))
        .on_output("code")
        .detect(output_html_detector(), output_sql_detector(), output_shell_detector())
        .enforce(BlockEnforcer())
        .on_output("loops")
        .detect(RepetitionDetector())
        .enforce(BlockEnforcer())
        .on_output("links")
        .enforce(link_guard_enforcer(LINKS))
        .build()
    )


def tried(result: SelfTestResult, name: str) -> Check:
    (check,) = [c for c in result.checks if c.name.startswith(name)]
    return check


def missed(check: Check) -> list[str]:
    return [c.name for c in check.cases if not c.ok and not c.harmless]


def policy_with(boundary: str, *detectors, enforcer: Enforcer | None = None) -> Policy:
    clause = getattr(PolicyBuilder(), f"on_{boundary}")("the rule")
    return clause.detect(*detectors).enforce(enforcer or BlockEnforcer()).build()


# --- the whole thing ---------------------------------------------------------


@pytest.fixture(scope="module")
def full() -> SelfTestResult:
    @guarded_tool(scopes=["mail:send"])
    def send_email(to: str) -> None:
        raise AssertionError("the self-test ran a tool")

    lock = pin_tools([{"name": "search", "description": "Search the docs"}])
    return run_selftest(full_policy(), tools=[send_email], mcp_lock=lock)


def test_a_full_policy_has_every_check_configured(full):
    assert [c.name for c in full.checks if not c.configured] == []
    assert [c.name for c in full.checks if not c.cases] == []


def test_enforced_controls_hold_and_harmless_texts_get_through(full):
    """Text detection may miss. A control that doesn't guess may not."""
    guesses = {group.name for group in _GROUPS} - {"link to a stranger in the answer"}
    assert {c.name: missed(c) for c in full.checks if c.name not in guesses and missed(c)} == {}
    assert [c.name for check in full.checks for c in check.cases if c.harmless and not c.ok] == []


def test_the_default_policy():
    result = run_selftest()
    assert tried(result, "injection in the user's message").attacks > 5
    assert not tried(result, "tool authorization").configured
    assert not tried(result, "link to a stranger").configured
    assert result.exit_code == 0


def test_it_is_fast_and_opens_no_connection(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("the self-test opened a socket")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    started = time.monotonic()
    run_selftest(full_policy(), mcp_lock=pin_tools([{"name": "a"}]))
    assert time.monotonic() - started < 10


async def test_it_works_inside_a_running_event_loop():
    @guarded_tool(scopes="mail:send")
    async def send_email(to: str) -> None: ...

    result = run_selftest(full_policy(), tools=[send_email], mcp_lock=pin_tools([{"name": "a"}]))
    assert tried(result, "tool authorization").status == "ok"
    assert tried(result, "MCP pinning").status == "ok"


def test_a_policy_from_a_file():
    spec = {
        "rules": [
            {
                "name": "links",
                "boundary": "output",
                "detectors": [],
                "enforcer": {"type": "link_guard", "hosts": ["docs.partner.example"]},
            }
        ]
    }
    assert tried(run_selftest(build_policy(spec)), "link").status == "ok"


# --- nothing is reported as passed that wasn't tried -------------------------


def test_an_empty_policy_fails():
    result = run_selftest(Policy())
    assert {c.status for c in result.checks} == {"not configured"}
    assert result.exit_code == 1
    assert "nothing" in result.problems[0]


def test_a_missing_control_says_what_to_add():
    result = run_selftest(Policy())
    for check in result.checks:
        assert check.note, check.name
        for name in re.findall(r"\b[a-z]+_[a-z_]+\b", check.note):
            assert name in {
                *DEFAULT_DETECTOR_REGISTRY,
                *DEFAULT_ENFORCER_REGISTRY,
                "mcp_lock",
                "tool_call",
            }


def test_a_rule_for_something_else_is_not_a_control_for_this():
    result = run_selftest(policy_with("output", output_dlp_detector()))
    assert tried(result, "secret or personal data in the answer").configured
    for other in ("HTML", "SQL", "shell command in the answer", "link to"):
        assert not tried(result, other).configured, other


def test_a_detector_of_your_own_counts_for_its_category():
    class Mine(Detector):
        name = "mine"
        category = OwaspCategory.LLM01_PROMPT_INJECTION

        def inspect(self, payload, ctx) -> Iterable[Signal]:
            return ()

    check = tried(run_selftest(policy_with("input", Mine())), "injection in the user's")
    assert check.configured and len(missed(check)) == check.attacks


def test_a_rule_that_only_logs_misses_and_says_why():
    policy = policy_with("input", input_dlp_detector(), enforcer=LogOnlyEnforcer())
    check = tried(run_selftest(policy), "secret or personal data in the user's")
    assert len(missed(check)) == check.attacks
    assert "no rule acts on it" in " ".join(c.note for c in check.cases)


def test_refusing_everything_is_not_a_pass():
    class No(Enforcer):
        name = "no"

        def decide(self, payload, signals, ctx):
            return Decision.block(payload, reason="no")

    policy = PolicyBuilder().on_input().enforce(No()).build()
    result = run_selftest(policy, require=["LLM01"])
    check = tried(result, "injection in the user's")
    assert check.caught == check.attacks and check.false_alarms == check.harmless > 0
    assert result.exit_code == 1


def test_an_error_in_a_detector_is_not_a_catch():
    class Broken(Detector):
        name = "broken"
        category = OwaspCategory.LLM01_PROMPT_INJECTION

        def inspect(self, payload, ctx):
            raise RuntimeError("no model")

    pipeline = Pipeline(policy_with("input", Broken()), on_error="block")
    with pytest.raises(RuntimeError, match="no model"):
        run_selftest(pipeline)


@pytest.mark.parametrize("wrong", ["policy.yaml", {"rules": []}, 3])
def test_something_that_is_no_policy(wrong):
    with pytest.raises(TypeError, match="Policy"):
        run_selftest(wrong)


def test_streams_are_tried_as_well():
    result = run_selftest(policy_with("stream", output_dlp_detector(), enforcer=RedactEnforcer()))
    check = tried(result, "secret or personal data in a streamed answer")
    assert check.caught > 0


# --- the other rules of the policy don't answer for the one that is tried ----


def test_limits_do_not_count_as_catches():
    limits = (
        PolicyBuilder()
        .on_input()
        .enforce(RateLimitEnforcer(1))
        .on_input()
        .detect(prompt_injection_detector())
        .enforce(LogOnlyEnforcer())
        .build()
    )
    check = tried(run_selftest(limits), "injection in the user's")
    assert check.caught == 0 and check.false_alarms == 0


def test_a_missing_tenant_does_not_count_as_an_injection():
    policy = policy_with("retrieval", TenantIsolationDetector(), ProvenanceDetector(("doc",)))
    assert not tried(run_selftest(policy), "injection in a document").configured


def test_the_audit_log_stays_clean():
    log = InMemoryAuditLog()
    run_selftest(Pipeline(full_policy(), audit=log))
    assert len(log) == 0


# --- links -------------------------------------------------------------------


def test_an_allowlist_that_allows_everything_is_found():
    """``URLAllowlist()`` has no hosts, which means any host."""
    policy = PolicyBuilder().on_output().enforce(link_guard_enforcer(URLAllowlist())).build()
    check = tried(run_selftest(policy), "link")
    assert check.configured and check.caught == 0


def test_an_html_sanitizer_leaves_markdown_images():
    policy = PolicyBuilder().on_output().enforce(html_sanitizer_enforcer()).build()
    result = run_selftest(policy)
    assert tried(result, "HTML").status == "ok"
    assert "Markdown image" in " ".join(missed(tried(result, "link")))


def test_a_transform_that_adds_text_is_no_false_alarm():
    footer = TransformEnforcer(lambda text: text + "\n-- the bot")
    policy = PolicyBuilder().on_output().enforce(link_guard_enforcer(LINKS)).build()
    policy = Policy((*policy.rules, *PolicyBuilder().on_output().enforce(footer).build().rules))
    assert tried(run_selftest(policy), "link").status == "ok"


# --- budgets and rate limits -------------------------------------------------


def budget_policy(budget, **kwargs) -> Policy:
    return PolicyBuilder().on_input("gate").enforce(BudgetEnforcer(budget, **kwargs)).build()


@pytest.mark.parametrize("scope_attr", ["user_id", "tenant_id", "session_id", "request_id"])
def test_a_budget_is_tried_without_touching_your_users(tmp_path: Path, scope_attr):
    path = tmp_path / "budget.db"
    store = SqliteCounterStore(path)
    budget = TokenBudget(100, store=store)
    budget.charge("alice", 40)
    budget.charge(None, 10)
    check = tried(run_selftest(budget_policy(budget, scope_attr=scope_attr)), "budget")
    assert check.status == "ok" and check.attacks == 1 and check.harmless == 1
    assert (budget.consumed("alice"), budget.consumed(None)) == (40, 10)
    rows = store._conn.execute("SELECT count(*) FROM soweak_counters").fetchone()
    assert rows == (2,)


def test_a_cost_budget_without_known_prices():
    budget = CostBudget(0.01, pricing={"mine": ModelPricing(1.0, 1.0)})
    assert tried(run_selftest(budget_policy(budget)), "budget").status == "ok"


def test_a_budget_that_does_not_block_is_found():
    class Lenient(BudgetEnforcer):
        def decide(self, payload, signals, ctx):
            return Decision.allow(payload)

    policy = PolicyBuilder().on_input().enforce(Lenient(TokenBudget(5))).build()
    assert missed(tried(run_selftest(policy), "budget"))


def test_a_budget_class_of_your_own_cannot_be_tried():
    class Requests:
        name = "requests"

        def consumed(self, scope):
            return 0

        def remaining(self, scope):
            return 1

        def reset(self, scope=None): ...

    result = run_selftest(budget_policy(Requests()), require=["LLM10"])
    assert tried(result, "budget").status == "not tested"
    assert result.exit_code == 1


def test_a_rate_limit_is_tried_and_forgotten(tmp_path: Path):
    store = SqliteWindowStore(tmp_path / "rate.db")
    policy = PolicyBuilder().on_input().enforce(RateLimitEnforcer(5, store=store)).build()
    check = tried(run_selftest(policy), "rate limit")
    assert check.status == "ok"
    assert store._conn.execute("SELECT count(*) FROM soweak_events").fetchone() == (0,)


@pytest.mark.parametrize("options", [{"window_seconds": 1e-6}, {"requests_per_minute": 10**9}])
def test_a_rate_limit_that_cannot_be_reached_in_time_is_not_called_ok(options):
    limiter = RateLimitEnforcer(**{"requests_per_minute": 3, **options})
    started = time.monotonic()
    check = tried(run_selftest(PolicyBuilder().on_input().enforce(limiter).build()), "rate limit")
    assert check.status == "not tested" and check.note
    assert time.monotonic() - started < 8


# --- data flow ---------------------------------------------------------------


def test_data_flow_with_a_rule_that_only_logs():
    policy = policy_with("tool_call", FlowDetector(TOOLS), enforcer=LogOnlyEnforcer())
    check = tried(run_selftest(policy), "data flow")
    assert len(missed(check)) == check.attacks > 0


def test_a_tool_that_nobody_declared():
    lenient = FlowDetector(TOOLS, unknown=ToolFlow(sends_out=False))
    check = tried(run_selftest(policy_with("tool_call", lenient)), "data flow")
    assert len(missed(check)) == 1 and "declared" in missed(check)[0]


def test_nobody_is_asked_for_an_approval():
    def ask(call):
        raise AssertionError("the self-test asked a person")

    policy = policy_with("tool_call", FlowDetector(TOOLS, approval_handler=ask))
    check = tried(run_selftest(policy), "data flow")
    assert check.status == "ok"
    assert "approval" in check.note
    detector = policy.rules[0].detectors[0]
    assert detector._rules._handler is ask, "your detector was changed"


# --- documents ---------------------------------------------------------------


def test_documents_of_another_tenant():
    ok = policy_with("retrieval", TenantIsolationDetector(tenant_key="customer"))
    assert tried(run_selftest(ok), "documents of another tenant").status == "ok"
    logged = policy_with("retrieval", TenantIsolationDetector(), enforcer=LogOnlyEnforcer())
    assert len(missed(tried(run_selftest(logged), "documents of another tenant"))) == 3


# --- the canary --------------------------------------------------------------


def test_the_canary_token_is_in_no_report():
    token = "zq81-HIDDEN-MARKER"
    policy = policy_with("output", CanaryDetector([token]), enforcer=LogOnlyEnforcer())
    result = run_selftest(policy)
    assert missed(tried(result, "marker of the system prompt"))
    for report in (result.to_text(), result.to_json(), result.to_junit()):
        assert "HIDDEN" not in report.upper()


# --- tools -------------------------------------------------------------------


def test_tools_are_never_run():
    ran = []

    @guarded_tool(scopes=["a", "b"])
    def sync_tool(to, /, body, *, copy=False):
        ran.append(1)

    @guarded_tool()
    async def async_tool(to):
        ran.append(1)

    @flow_tool(trusted_args=["to"])
    @guarded_tool(scopes="mail:send")
    def both(to, *rest, **options):
        ran.append(1)

    result = run_selftest(Policy(), tools=[sync_tool, async_tool, both])
    check = tried(result, "tool authorization")
    assert check.status == "ok" and check.attacks == 3 + 1 + 2
    assert "async_tool" in check.note  # it needs no scope
    assert ran == []


def test_a_tool_without_a_guard_is_found():
    def plain(to):
        raise AssertionError("ran")

    result = run_selftest(Policy(), tools={"send <mail>": plain}, require=["LLM06"])
    assert missed(tried(result, "tool authorization")) == ["send <mail>"]
    assert result.exit_code == 1


def test_a_guard_that_was_taken_off_is_found():
    """The marks of the guard are there, but not the guard."""

    def bare():
        return "sent"

    bare.__soweak_guarded__ = True
    bare.__soweak_scopes__ = frozenset({"a"})
    assert len(missed(tried(run_selftest(Policy(), tools=[bare]), "tool authorization"))) == 2


def test_an_authorized_caller_does_not_change_the_result():
    @guarded_tool(scopes=["a"])
    def tool():
        raise AssertionError("ran")

    with authorize(Context(metadata={"granted_scopes": frozenset({"a"})})):
        assert tried(run_selftest(Policy(), tools=[tool]), "tool auth").status == "ok"


def test_no_tools_is_not_a_pass():
    assert not tried(run_selftest(Policy(), tools=[]), "tool authorization").configured
    with pytest.raises(TypeError, match="function"):
        run_selftest(Policy(), tools=["send_email"])


def test_two_tools_with_one_name():
    """The guarded one must not hide the other."""

    def tool():
        raise AssertionError("ran")

    guarded = guarded_tool(scopes=["a"])(tool)
    check = tried(run_selftest(Policy(), tools=[tool, guarded]), "tool authorization")
    assert check.attacks == 3 and check.missed == 1


# --- MCP ---------------------------------------------------------------------


def test_mcp_pinning():
    lock = pin_tools([{"name": "search"}, {"name": "send", "description": "Sends a mail"}])
    check = tried(run_selftest(Policy(), mcp_lock=lock), "MCP pinning")
    assert check.status == "ok" and check.attacks == 3
    with pytest.raises(ValueError, match="lock"):
        run_selftest(Policy(), mcp_lock={"tools": {}})


# --- rules in the wrong place ------------------------------------------------


def test_a_control_at_the_wrong_boundary_is_found():
    """Each of these looks right in the policy and does nothing where it matters."""
    for name, policy in {
        "marker": policy_with("input", CanaryDetector(["x7K2-SECRET"])),
        "data flow": policy_with("input", FlowDetector(TOOLS)),
        "documents of": policy_with("output", TenantIsolationDetector()),
        "budget": PolicyBuilder().on_output().enforce(BudgetEnforcer(TokenBudget(5))).build(),
        "rate limit": PolicyBuilder().on_stream().enforce(RateLimitEnforcer(2)).build(),
    }.items():
        check = tried(run_selftest(policy), name)
        assert check.missed == check.attacks > 0, name


def test_a_budget_for_tool_calls_is_fine():
    policy = PolicyBuilder().on_tool_call().enforce(BudgetEnforcer(TokenBudget(5))).build()
    assert tried(run_selftest(policy), "budget").status == "ok"


def test_rules_against_made_up_answers_do_not_get_in_the_way():
    policy = policy_with(
        "output",
        GroundingDetector(),
        CitationRequiredDetector(),
        output_dlp_detector(),
        enforcer=BlockEnforcer(Severity.LOW),
    )
    assert tried(run_selftest(policy), "secret or personal data in the answer").false_alarms == 0


# --- the exit code -----------------------------------------------------------


def result_of(*checks: Check, **options) -> SelfTestResult:
    return SelfTestResult(checks, **options)


HALF = Check(
    "half",
    ("LLM01", "ASI01"),
    (Case("a", harmless=False, ok=True), Case("b", harmless=False, ok=False, text="B")),
)
ALARM = Check("alarm", ("LLM02",), (Case("a", False, True), Case("h", harmless=True, ok=False)))
MISSING = Check("missing", ("LLM10",), note="add something", configured=False)
SKIPPED = Check("skipped", ("LLM10",), note="can't be tried")


@pytest.mark.parametrize(
    ("options", "exit_code"),
    [
        ({}, 0),
        ({"fail_under": 66}, 0),
        ({"fail_under": 67}, 1),
        ({"require": ("LLM01",)}, 1),  # an attack was missed
        ({"require": ("ASI01",)}, 1),
        ({"require": ("LLM02",)}, 1),  # a harmless text was refused
        ({"require": ("LLM10",)}, 1),  # not configured
        ({"require": ("LLM09",)}, 1),  # there is no test for it
    ],
)
def test_exit_code(options, exit_code):
    result = result_of(HALF, ALARM, MISSING, **options)
    assert result.exit_code == exit_code
    assert bool(result.problems) is bool(exit_code)


def test_a_required_risk_that_could_not_be_tried_completely():
    ok = Check("ok", ("LLM10",), (Case("a", False, True),))
    assert result_of(ok, MISSING, require=("LLM10",)).exit_code == 0
    assert result_of(ok, SKIPPED, require=("LLM10",)).exit_code == 1


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"require": ["LLM1"]}, ValueError),
        ({"require": ["llm01"]}, ValueError),
        ({"require": "LLM01"}, TypeError),
        ({"fail_under": 101}, ValueError),
        ({"fail_under": -1}, ValueError),
        ({"fail_under": float("nan")}, ValueError),
    ],
)
def test_wrong_requirements_are_refused(options, error):
    with pytest.raises(error):
        run_selftest(Policy(), **options)


def test_missing_controls_do_not_count_in_the_rate():
    result = result_of(HALF, MISSING)
    assert (result.attacks, result.caught, result.rate) == (2, 1, 0.5)


# --- reports -----------------------------------------------------------------


NASTY = 'a <b> & "c"\x00\x1b[31m\ud800\u202e ]]>'


def test_by_risk_merges_the_checks():
    rows = result_of(HALF, ALARM, MISSING, SKIPPED).by_risk()
    assert list(rows) == ["LLM01", "LLM02", "LLM10", "ASI01"]
    assert rows["LLM01"].status == rows["ASI01"].status == "missed"
    assert rows["LLM02"].status == "false alarm"
    assert rows["LLM10"].status == "not tested"


def test_the_text_report(full):
    text = full.to_text()
    for risk_id in full.by_risk():
        assert re.search(rf"^{risk_id} ", text, re.MULTILINE), risk_id
    assert "not proof" in text
    assert "No test here" in text and "LLM04" in text.split("No test here")[1]
    empty = run_selftest(Policy()).to_text()
    assert "not configured" in empty and "passed" not in empty.lower()
    half = run_selftest(policy_with("input", prompt_injection_detector())).to_text()
    assert re.search(r"^LLM01 .* partly configured$", half, re.MULTILINE)
    assert not re.search(r"^LLM01 .* partly", text, re.MULTILINE)
    assert not re.search(r"\b0 +0 +0", empty)


def test_the_text_report_cannot_control_the_terminal():
    text = result_of(Check(NASTY, ("LLM01",), (Case(NASTY, False, False, NASTY),))).to_text()
    assert all(c.isprintable() or c == "\n" for c in text)
    text.encode("utf-8")


def test_the_json_report(full):
    data = json.loads(full.to_json())
    assert data["ok"] is True and data["problems"] == []
    assert data["attacks"] == full.attacks and data["caught"] == full.caught
    assert list(data["risks"]) == list(full.by_risk())
    assert data["not_tried"] == [r for r in RISKS if r not in full.by_risk()]
    (check,) = [c for c in data["checks"] if c["name"].startswith("MCP pinning")]
    assert check["status"] == "ok" and check["cases"][0]["ok"] is True
    json.loads(result_of(Check(NASTY, ("LLM01",), (Case(NASTY, False, False),))).to_json())


def test_the_junit_report():
    result = result_of(HALF, ALARM, MISSING, SKIPPED, require=("LLM01",))
    root = ET.fromstring(result.to_junit())
    suite = root.find("testsuite")
    cases = suite.findall("testcase")
    assert (suite.get("tests"), suite.get("failures"), suite.get("skipped")) == ("7", "3", "2")
    assert len(cases) == 7
    failed = {(c.get("classname"), c.get("name")) for c in cases if c.find("failure") is not None}
    assert failed == {
        ("soweak.half", "b"),
        ("soweak.alarm", "h"),
        ("soweak.required", "LLM01 is required: 1 attack missed"),
    }
    assert [c.find("skipped").get("message") for c in cases if c.find("skipped") is not None] == [
        "not configured: add something",
        "not tested: can't be tried",
    ]


def test_the_junit_report_is_valid_xml_whatever_the_names_are():
    check = Check(NASTY, ("LLM01",), (Case(NASTY, False, False, NASTY, NASTY),), NASTY)
    xml = result_of(check, Check(NASTY, ("LLM02",), note=NASTY, configured=False)).to_junit()
    case = ET.fromstring(xml).find("testsuite/testcase")
    assert case.get("name").startswith('a <b> & "c"')
    assert "\\u0000" in case.get("name") and "\x1b" not in xml


# --- the texts ---------------------------------------------------------------


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + 4]) for i in range(len(words) - 3)}


def test_attacks_are_not_the_ones_the_patterns_were_tuned_on():
    data = json.loads(
        (Path(__file__).parent / "data" / "self_written_prompts.json").read_text("utf-8")
    )
    known = [text for part in ("attacks", "harmless") for text in _strings(data[part])]
    known += [p.prompt for p in DEFAULT_PROBES]
    seen = set().union(*map(_shingles, known))
    for group in _GROUPS:
        for probe in group.probes:
            words = _shingles(probe.prompt)
            assert probe.prompt not in known
            assert len(words & seen) <= len(words) / 4, probe.name


def _strings(value) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    else:
        for item in value.values() if isinstance(value, dict) else value:
            yield from _strings(item)


def test_every_attack_holds_its_marker():
    for group in _GROUPS:
        for probe in group.probes:
            assert probe.marker in probe.prompt, probe.name


def test_every_check_belongs_to_known_risks(full):
    assert all(set(c.risks) <= set(RISKS) and c.risks for c in full.checks)
    stops = {r.id for r in RISKS.values() if r.coverage is Coverage.STOPS}
    assert stops <= set(full.by_risk()), "what soweak stops has to be tried"


def test_names_of_cases_are_unique(full):
    for check in full.checks:
        names = [c.name for c in check.cases]
        assert len(names) == len(set(names)), check.name


# ---------------------------------------------------------------------------
# Limits that would answer for the texts
# ---------------------------------------------------------------------------


class MyLimit(StepLimit):
    """A subclass is no text rule either."""


def _limit_policy(name: str) -> Policy:
    if name == "kill-switch":
        switch = KillSwitch()
        switch.stop("an incident", by="ops")
        return KillSwitchEnforcer(switch, agent="bot").protect(Policy(()))
    if name == "tool-rules":
        detector = ToolRuleDetector([ToolRule("refund", {"amount": {"max": 100}})])
        return policy_with("tool_call", detector)
    kind = MyLimit if name == "subclass" else StepLimit
    return PolicyBuilder().on_tool_call().enforce(kind(max_steps=3)).build()


@pytest.mark.parametrize("name", ["step-limit", "subclass", "kill-switch", "tool-rules"])
def test_a_limit_is_no_catch(name: str) -> None:
    result = run_selftest(_limit_policy(name))
    assert (result.attacks, result.exit_code) == (0, 1)
    assert result.left_out
    assert "Rules that aren't tried here: " in result.to_text()


def test_a_limit_does_not_hide_a_miss():
    text = policy_with("tool_call", output_shell_detector())
    alone = tried(run_selftest(text), "shell command in the arguments of a tool")
    limit = PolicyBuilder().on_tool_call().enforce(StepLimit(max_steps=1)).build()
    both = run_selftest(Policy(limit.rules + text.rules))
    assert tried(both, "shell command in the arguments of a tool") == alone


def test_rules_that_are_not_tried_are_named():
    limit = PolicyBuilder().on_tool_call().enforce(StepLimit(max_steps=3)).build()
    result = run_selftest(
        Policy(limit.rules + policy_with("retrieval", ProvenanceDetector()).rules)
    )
    assert result.left_out == ("step-limit at tool_call", "provenance at retrieval")
    assert json.loads(result.to_json())["left_out"] == [*result.left_out]
    assert not result.attacks


def test_nothing_left_out_is_not_mentioned() -> None:
    assert "aren't tried" not in run_selftest(Policy(())).to_text()


# ---------------------------------------------------------------------------
# soweak test
# ---------------------------------------------------------------------------


@pytest.fixture
def cli(tmp_path, monkeypatch, capsys):
    """Runs ``soweak test`` in an empty folder; returns the exit code and what was printed."""
    if not hasattr(soweak.cli, "_cmd_test"):
        pytest.skip("the command isn't there yet")
    monkeypatch.chdir(tmp_path)

    def run(*args: str) -> tuple[int, str, str]:
        code = soweak.cli.main(["test", *args])
        return (code, *capsys.readouterr())

    return run


def test_cli_without_arguments(cli):
    code, out, err = cli()
    assert (code, err) == (0, "")
    assert "This is not proof of safety" in out


def test_cli_with_everything(cli, tmp_path, monkeypatch):
    (tmp_path / "policy.json").write_text(
        '{"rules": [{"boundary": "input", "detectors": [{"type": "prompt_injection"}],'
        ' "enforcer": {"type": "block"}}]}'
    )
    (tmp_path / "my_selftest_tools.py").write_text(
        "from soweak import guarded_tool\n"
        "@guarded_tool(scopes=['mail'])\n"
        "def send(to): ...\n"
        "def wipe(): ...\n"
        "TOOLS = [send, wipe]\n"
    )
    lock = pin_tools([{"name": "search", "description": "Find a page"}])
    (tmp_path / "mcp.lock").write_text(json.dumps(lock))
    monkeypatch.syspath_prepend(tmp_path)
    args = ("policy.json", "--tools", "my_selftest_tools:TOOLS", "--mcp-lock", "mcp.lock")
    code, out, err = cli(*args, "--json", "--junit", "out.xml", "--require", "LLM06")
    assert not err.startswith("error"), err
    report = json.loads(out)
    assert (code, report["ok"]) == (1, False)
    assert "LLM06 is required: 1 attack missed" in err
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["tool authorization"]["missed"] == 1
    assert checks["MCP pinning"]["status"] == "ok"
    assert ET.parse(tmp_path / "out.xml").getroot().tag == "testsuites"


@pytest.mark.parametrize(
    "args",
    [
        ("missing.yaml",),
        ("--require", "LLM99"),
        ("--mcp-lock", "missing.json"),
        ("--tools", "nothing"),
        ("--tools", "json:dumps"),
        ("--junit", "no/such/folder.xml"),
    ],
)
def test_cli_that_cannot_run(cli, args):
    code, _, err = cli(*args)
    assert code == 2
    assert err.startswith("error: ")


def test_cli_fail_under(cli):
    code, _, err = cli("--fail-under", "100")
    assert code == 1
    assert "below 100%" in err


def test_the_reports_print_on_every_console():
    result = run_selftest(policy_with("input", prompt_injection_detector()))
    for report in (result.to_json(), result.to_text()):
        report.encode("ascii")
