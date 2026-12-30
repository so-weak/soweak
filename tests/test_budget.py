"""LLM10 budget and rate-limit tests."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass

import pytest

from soweak import (
    Action,
    Boundary,
    BudgetEnforcer,
    BudgetExceededError,
    Context,
    CostBudget,
    InMemoryCounterStore,
    ModelPricing,
    Payload,
    Pipeline,
    PolicyBuilder,
    RateLimitEnforcer,
    RateLimiter,
    SqliteCounterStore,
    SqliteWindowStore,
    TokenBudget,
)
from soweak.budget import DEFAULT_PRICING

# ---------------- TokenBudget ----------------


def test_token_budget_tracks_per_scope():
    b = TokenBudget(limit=100)
    b.charge("alice", 30)
    b.charge("alice", 50)
    b.charge("bob", 90)
    assert b.consumed("alice") == 80
    assert b.consumed("bob") == 90
    assert b.remaining("alice") == 20


def test_token_budget_raises_when_exceeded():
    b = TokenBudget(limit=10)
    b.charge("u", 8)
    with pytest.raises(BudgetExceededError) as exc:
        b.charge("u", 5)
    assert exc.value.scope == "u"
    assert exc.value.limit == 10
    assert exc.value.attempted == 13
    # State unchanged on failure
    assert b.consumed("u") == 8


def test_token_budget_rejects_negative():
    b = TokenBudget(limit=10)
    with pytest.raises(ValueError):
        b.charge("u", -1)


def test_token_budget_reset():
    b = TokenBudget(limit=10)
    b.charge("a", 5)
    b.charge("b", 5)
    b.reset("a")
    assert b.consumed("a") == 0
    assert b.consumed("b") == 5
    b.reset()
    assert b.consumed("b") == 0


def test_token_budget_invalid_limit():
    with pytest.raises(ValueError):
        TokenBudget(limit=0)


# ---------------- CostBudget ----------------


def test_cost_budget_with_default_pricing():
    b = CostBudget(limit_usd=1.0)
    cost = b.charge("alice", "gpt-4o-mini", input_tokens=1000, output_tokens=1000)
    assert cost == pytest.approx(0.00015 + 0.00060)


def test_cost_budget_raises_when_exceeded():
    b = CostBudget(limit_usd=0.001)
    with pytest.raises(BudgetExceededError):
        b.charge("u", "gpt-4o", input_tokens=10_000, output_tokens=10_000)


def test_cost_budget_unknown_model():
    b = CostBudget(limit_usd=10.0)
    with pytest.raises(KeyError, match="no pricing"):
        b.charge("u", "non-existent-model", 100, 100)


def test_cost_budget_custom_pricing_registration():
    b = CostBudget(limit_usd=1.0)
    b.register_pricing("custom-llm", ModelPricing(input_per_1k=0.001, output_per_1k=0.002))
    cost = b.charge("u", "custom-llm", input_tokens=1000, output_tokens=1000)
    assert cost == pytest.approx(0.003)


# ---------------- BudgetEnforcer ----------------


def test_budget_enforcer_blocks_when_exhausted():
    b = TokenBudget(limit=10)
    b.charge("alice", 10)
    enf = BudgetEnforcer(b, scope_attr="user_id")
    ctx = Context(user_id="alice")
    d = enf.decide(Payload(Boundary.INPUT, text="x"), [], ctx)
    assert d.action is Action.BLOCK
    assert "exhausted" in d.reason


def test_budget_enforcer_allows_when_room_left():
    b = TokenBudget(limit=100)
    b.charge("alice", 50)
    enf = BudgetEnforcer(b, scope_attr="user_id")
    ctx = Context(user_id="alice")
    d = enf.decide(Payload(Boundary.INPUT, text="x"), [], ctx)
    assert d.action is Action.ALLOW


def test_budget_enforcer_uses_default_scope_when_attr_missing():
    b = TokenBudget(limit=10)
    b.charge("default", 10)
    enf = BudgetEnforcer(b, scope_attr="user_id")
    ctx = Context()  # no user_id
    d = enf.decide(Payload(Boundary.INPUT, text="x"), [], ctx)
    assert d.action is Action.BLOCK


# ---------------- RateLimitEnforcer ----------------


def test_rate_limit_enforcer_blocks_after_limit():
    enf = RateLimitEnforcer(requests_per_minute=2, scope_attr="user_id")
    ctx = Context(user_id="alice")
    p = Payload(Boundary.INPUT, text="x")
    assert enf.decide(p, [], ctx).action is Action.ALLOW
    assert enf.decide(p, [], ctx).action is Action.ALLOW
    assert enf.decide(p, [], ctx).action is Action.BLOCK


def test_rate_limit_isolates_per_scope():
    enf = RateLimitEnforcer(requests_per_minute=1)
    p = Payload(Boundary.INPUT, text="x")
    assert enf.decide(p, [], Context(user_id="a")).action is Action.ALLOW
    assert enf.decide(p, [], Context(user_id="b")).action is Action.ALLOW
    assert enf.decide(p, [], Context(user_id="a")).action is Action.BLOCK


def test_rate_limiter_standalone():
    r = RateLimiter(requests_per_minute=2)
    assert r.allow("u")
    assert r.allow("u")
    assert not r.allow("u")


# ---------------- a refused charge still counts as spent ----------------


def test_budget_gate_closes_after_a_charge_crosses_the_limit():
    """The documented flow: gate, call the model, charge what it really used.
    A charge that doesn't fit used to vanish, so the gate never closed."""
    budget = TokenBudget(limit=10_000)
    gate = Pipeline(PolicyBuilder().on_input().enforce(BudgetEnforcer(budget)).build())
    ctx = Context(user_id="u")
    used = 0
    for _ in range(50):
        if gate.check_input("hi", ctx).blocked:
            break
        used += 3_000
        with contextlib.suppress(BudgetExceededError):
            budget.charge("u", 3_000)
    assert used == 12_000
    assert budget.remaining("u") == 0
    assert budget.consumed("u") == 9_000


def test_cost_budget_gate_closes_after_a_charge_crosses_the_limit():
    budget = CostBudget(limit_usd=1.0, pricing={"m": ModelPricing(1.0, 1.0)})
    budget.charge("u", "m", input_tokens=900, output_tokens=0)
    with pytest.raises(BudgetExceededError):
        budget.charge("u", "m", input_tokens=200, output_tokens=0)
    assert budget.remaining("u") == 0.0
    assert budget.consumed("u") == pytest.approx(0.9)


def test_refused_preflight_charge_leaves_no_trace():
    tokens = TokenBudget(limit=10)
    tokens.charge("u", 8)
    with pytest.raises(BudgetExceededError):
        tokens.charge("u", 5, preflight=True)
    assert tokens.remaining("u") == 2
    assert tokens.charge("u", 2, preflight=True) == 10

    cost = CostBudget(limit_usd=1.0, pricing={"m": ModelPricing(1.0, 1.0)})
    with pytest.raises(BudgetExceededError):
        cost.charge("u", "m", 5_000, 0, preflight=True)
    assert cost.remaining("u") == 1.0


def test_preflight_charge_is_refused_once_the_budget_is_overdrawn():
    budget = TokenBudget(limit=10)
    budget.charge("u", 8)
    with pytest.raises(BudgetExceededError):
        budget.charge("u", 5)
    with pytest.raises(BudgetExceededError):
        budget.charge("u", 1, preflight=True)


@pytest.mark.parametrize("scope", ["u", None])
def test_reset_clears_the_overage(scope):
    budget = TokenBudget(limit=10)
    with pytest.raises(BudgetExceededError):
        budget.charge("u", 50)
    budget.reset(scope)
    assert budget.remaining("u") == 10


def test_reset_leaves_other_budgets_in_the_same_store_alone(tmp_path):
    for store in (InMemoryCounterStore(), SqliteCounterStore(tmp_path / "b.db")):
        with store:
            tokens = TokenBudget(limit=100, name="tokens", store=store)
            other = TokenBudget(limit=100, name="tokens-batch", store=store)
            cost = CostBudget(limit_usd=1.0, store=store)
            tokens.charge("u", 50)
            other.charge("u", 70)
            cost.charge("u", "gpt-4o-mini", 1_000, 0)
            tokens.reset()
            assert tokens.consumed("u") == 0
            assert other.consumed("u") == 70
            assert cost.consumed("u") > 0


@pytest.mark.parametrize("tokens", [(-1, 0), (0, -1), (float("nan"), 0)])
def test_cost_budget_rejects_token_counts_that_would_refund(tokens):
    budget = CostBudget(limit_usd=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        budget.charge("u", "gpt-4o", *tokens)
    assert budget.consumed("u") == 0


def test_unknown_model_is_refused_not_free():
    budget = CostBudget(limit_usd=1.0)
    with pytest.raises(KeyError, match="register_pricing"):
        budget.charge("u", "model-from-next-year", 1_000_000, 0)


def test_default_prices_match_the_vendors_price_lists():
    """USD per million tokens, read off the vendors' pages on 2026-12-30."""
    per_million = {
        model: (round(p.input_per_1k * 1000, 6), round(p.output_per_1k * 1000, 6))
        for model, p in DEFAULT_PRICING.items()
    }
    assert per_million["claude-fable-5-2"] == (8, 40)
    assert per_million["claude-opus-5-6"] == (4, 20)
    assert per_million["claude-sonnet-5-6"] == (2, 10)
    assert per_million["claude-haiku-4-5"] == (1, 5)
    assert per_million["gemini-4-carbon"] == (4, 20)
    assert per_million["gemini-4-neon"] == (3, 15)
    assert per_million["gemini-4-hydrogen"] == (1.5, 7.5)
    assert per_million["gpt-4o"] == (2.5, 10)


# ---------------- scope_attr ----------------


@pytest.mark.parametrize(
    "build",
    [
        lambda attr: BudgetEnforcer(TokenBudget(10), scope_attr=attr),
        lambda attr: RateLimitEnforcer(10, scope_attr=attr),
    ],
)
def test_unknown_scope_attr_is_rejected(build):
    """A typo used to put every caller in one shared "default" bucket."""
    with pytest.raises(ValueError, match="usr_id.*user_id"):
        build("usr_id")
    for attr in ("user_id", "tenant_id", "session_id", "request_id"):
        build(attr)


def test_scope_attr_may_name_a_field_of_a_context_subclass():
    @dataclass
    class OrgContext(Context):
        org_id: str | None = None

    enf = RateLimitEnforcer(1, scope_attr="org_id")
    p = Payload(Boundary.INPUT, text="x")
    assert enf.decide(p, [], OrgContext(org_id="a")).action is Action.ALLOW
    assert enf.decide(p, [], OrgContext(org_id="b")).action is Action.ALLOW
    assert enf.decide(p, [], OrgContext(org_id="a")).action is Action.BLOCK


# ---------------- one request, several scans ----------------


@pytest.mark.parametrize("key", ["part", "partial"])
def test_rate_limit_counts_a_request_once(key):
    enf = RateLimitEnforcer(requests_per_minute=1)
    ctx = Context(user_id="u")
    first = Payload(Boundary.INPUT, text="x", metadata={key: 0})
    later = Payload(Boundary.INPUT, text="x", metadata={key: 1})
    assert enf.decide(first, [], ctx).action is Action.ALLOW
    assert enf.decide(later, [], ctx).action is Action.ALLOW
    assert enf.decide(first, [], ctx).action is Action.BLOCK


# ---------------- async ----------------


async def test_enforcers_keep_store_io_off_the_event_loop(tmp_path):
    loop_thread = threading.get_ident()
    threads: list[int] = []

    class Counters(SqliteCounterStore):
        def get(self, key):
            threads.append(threading.get_ident())
            return super().get(key)

    class Windows(SqliteWindowStore):
        def count(self, *args):
            threads.append(threading.get_ident())
            return super().count(*args)

    payload, ctx = Payload(Boundary.INPUT, text="x"), Context(user_id="u")
    with Counters(tmp_path / "c.db") as counters, Windows(tmp_path / "w.db") as windows:
        await BudgetEnforcer(TokenBudget(10, store=counters)).adecide(payload, [], ctx)
        limiter = RateLimitEnforcer(1, store=windows)
        assert (await limiter.adecide(payload, [], ctx)).action is Action.ALLOW
        assert (await limiter.adecide(payload, [], ctx)).action is Action.BLOCK
    assert len(threads) >= 3
    assert loop_thread not in threads


@pytest.mark.parametrize("scope", [None, ""])
def test_usage_without_a_user_counts_against_the_limit(scope):
    """``budget.charge(scope=ctx.user_id, ...)`` for a caller who isn't logged in."""
    ctx = Context(user_id=scope)
    tokens = TokenBudget(limit=10)
    cost = CostBudget(limit_usd=1.0, pricing={"m": ModelPricing(1.0, 1.0)})
    charges = {
        tokens: lambda: tokens.charge(scope=ctx.user_id, tokens=10),
        cost: lambda: cost.charge(ctx.user_id, "m", input_tokens=1000, output_tokens=0),
    }
    for budget, charge in charges.items():
        pipeline = Pipeline(PolicyBuilder().on_input().enforce(BudgetEnforcer(budget)).build())
        assert pipeline.check_input("hi", ctx).allowed
        charge()
        assert pipeline.check_input("hi", ctx).blocked
        assert budget.remaining(ctx.user_id) == budget.remaining("default") == 0
        with pytest.raises(BudgetExceededError):
            charge()
        assert pipeline.check_input("hi", Context(user_id="u")).allowed


def test_reset_of_every_scope_includes_usage_without_a_user():
    budget = TokenBudget(limit=10)
    budget.charge(None, 10)
    budget.charge("u", 10)
    budget.reset()
    assert budget.consumed(None) == budget.consumed("u") == 0
