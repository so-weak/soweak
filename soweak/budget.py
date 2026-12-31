"""LLM10 — Unbounded Consumption: token and cost budgets, rate limits.

These are stateful trackers and enforcers. Instantiate once per scope
(per-process, per-user, per-tenant) and call ``charge`` from the call site
that actually consumes tokens (after the LLM call returns).

Example::

    from soweak import Pipeline, PolicyBuilder
    from soweak.budget import TokenBudget, BudgetEnforcer

    budget = TokenBudget(limit=1_000_000)  # 1M tokens per scope

    pipeline = Pipeline(
        PolicyBuilder()
        .on_input("budget-gate")
            .enforce(BudgetEnforcer(budget, scope_attr="user_id"))
        .build()
    )

    # Pre-call: pipeline blocks if budget is already exhausted.
    pipeline.check_input(prompt, ctx)

    # Post-call: charge actual usage. A charge that crosses the limit raises
    # BudgetExceededError and exhausts the scope, so the gate blocks from then on.
    budget.charge(scope=ctx.user_id, tokens=response.usage.total_tokens)

To reserve tokens *before* a call instead, use ``charge(..., preflight=True)``:
a refused reservation raises too, but leaves the budget untouched.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Protocol, runtime_checkable

from soweak.core.detector import Signal
from soweak.core.enforcer import Action, Decision, Enforcer
from soweak.core.types import Context, Payload
from soweak.storage import (
    IN_MEMORY_STORES,
    CounterStore,
    InMemoryCounterStore,
    InMemoryWindowStore,
    WindowStore,
)

# ---------------------------------------------------------------------------
# Budget protocol — every budget exposes the same minimal surface.
# ---------------------------------------------------------------------------


@runtime_checkable
class Budget(Protocol):
    """Protocol shared by :class:`TokenBudget`, :class:`CostBudget`, and any
    user-defined budget (e.g., request count, byte count).

    Enforcers that want to gate on "is this scope out of budget?" should
    type their parameter as :class:`Budget` rather than a concrete class so
    new budget types compose cleanly.
    """

    @property
    def name(self) -> str: ...

    def consumed(self, scope: str) -> float: ...

    def remaining(self, scope: str) -> float: ...

    def reset(self, scope: str | None = None) -> None: ...


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BudgetExceededError(RuntimeError):
    """Raised by ``Budget.charge`` when a charge would exceed the limit."""

    def __init__(self, budget_name: str, scope: str, limit: float, attempted: float) -> None:
        super().__init__(
            f"budget {budget_name!r} exceeded for scope {scope!r}: "
            f"attempted {attempted}, limit {limit}"
        )
        self.budget_name = budget_name
        self.scope = scope
        self.limit = limit
        self.attempted = attempted


class _StoredBudget:
    """Accounting shared by the built-in budgets."""

    _name: str
    _limit: float
    _store: CounterStore

    @property
    def name(self) -> str:
        return self._name

    @property
    def store(self) -> CounterStore:
        return self._store

    # A caller without a user id is "default", as in the enforcers.

    def _key(self, scope: str | None) -> str:
        return f"{self._name}:{scope or 'default'}"

    def _overage_key(self, scope: str | None) -> str:
        # Doesn't start with ``name:``, so no scope can be named to match it.
        return f"{self._name}!overage:{scope or 'default'}"

    def _overage(self, scope: str | None) -> float:
        """Refused charges: spent already, but kept out of ``consumed``."""
        return self._store.get(self._overage_key(scope))

    def _add(self, scope: str | None, amount: float, preflight: bool) -> float:
        limit = self._limit - self._overage(scope) if preflight else self._limit
        new = self._store.add(self._key(scope), amount, limit=limit)
        if new is None:
            attempted = self._store.get(self._key(scope)) + amount
            if not preflight:
                self._store.add(self._overage_key(scope), amount)
            raise BudgetExceededError(self._name, scope or "default", self._limit, attempted)
        return new

    def reset(self, scope: str | None = None) -> None:
        """Forget what ``scope`` used, or every scope of this budget.

        Budgets are told apart in a shared store by ``name``. Resetting every
        scope of budget ``"a"`` also resets a budget named ``"a:..."``.
        """
        if scope is None:
            self._store.reset_prefix(f"{self._name}:")
            self._store.reset_prefix(f"{self._name}!overage:")
        else:
            self._store.reset(self._key(scope))
            self._store.reset(self._overage_key(scope))


# ---------------------------------------------------------------------------
# Token budget
# ---------------------------------------------------------------------------


class TokenBudget(_StoredBudget):
    """Tracks integer token consumption per scope key (e.g. user, session,
    request).

    Backed by a pluggable :class:`~soweak.storage.CounterStore`. Defaults to
    in-process :class:`InMemoryCounterStore`; swap in
    :class:`~soweak.storage.SqliteCounterStore` (or your own Redis/Postgres
    backend) to persist across restarts and share across replicas.
    """

    def __init__(
        self,
        limit: int,
        name: str = "token-budget",
        store: CounterStore | None = None,
    ) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        self._limit = limit
        self._name = name
        self._store: CounterStore = store or InMemoryCounterStore()

    @property
    def limit(self) -> int:
        return int(self._limit)

    def charge(self, scope: str | None, tokens: int, *, preflight: bool = False) -> int:
        """Charge ``tokens`` against ``scope``. Returns new total. Raises
        :class:`BudgetExceededError` if the charge would exceed the limit.
        Without a scope (None or ``""``) it is ``"default"``, the one that
        :class:`BudgetEnforcer` checks for callers without a user id.

        By default the tokens are taken as already spent: after a refused
        charge ``remaining`` is 0, while ``consumed`` keeps the last total that
        fit. With ``preflight=True`` a refused charge changes nothing.
        """
        if not tokens >= 0:  # also catches NaN
            raise ValueError("tokens must be non-negative")
        return int(self._add(scope, float(tokens), preflight))

    def consumed(self, scope: str | None) -> int:
        return int(self._store.get(self._key(scope)))

    def remaining(self, scope: str | None) -> int:
        return max(0, int(self._limit - self.consumed(scope) - self._overage(scope)))


# ---------------------------------------------------------------------------
# Cost budget
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPricing:
    """Per-1k-token pricing in USD."""

    input_per_1k: float
    output_per_1k: float


#: List prices read off the vendors' pricing pages on 2026-12-30. Prices change:
#: pass your own ``pricing=`` or call :meth:`CostBudget.register_pricing` for
#: anything you bill on. A model missing here raises :class:`KeyError` when
#: charged; it is never free.
#:
#: Models whose price depends on the prompt length are left out, because one
#: flat price would undercount them. That is claude-haiku-5-5, the GPT-5.4 and
#: later flagships, and gemini-3.1-pro-preview.
DEFAULT_PRICING: dict[str, ModelPricing] = {
    # https://platform.claude.com/docs/en/about-claude/pricing
    "claude-fable-5-2": ModelPricing(input_per_1k=0.0080, output_per_1k=0.0400),
    "claude-opus-5-6": ModelPricing(input_per_1k=0.0040, output_per_1k=0.0200),
    "claude-sonnet-5-6": ModelPricing(input_per_1k=0.0020, output_per_1k=0.0100),
    "claude-sonnet-4-5": ModelPricing(input_per_1k=0.0030, output_per_1k=0.0150),
    "claude-haiku-4-5": ModelPricing(input_per_1k=0.0010, output_per_1k=0.0050),
    # https://developers.openai.com/api/docs/pricing
    "gpt-4o": ModelPricing(input_per_1k=0.0025, output_per_1k=0.0100),
    "gpt-4o-mini": ModelPricing(input_per_1k=0.00015, output_per_1k=0.00060),
    # https://ai.google.dev/gemini-api/docs/pricing
    "gemini-4-carbon": ModelPricing(input_per_1k=0.0040, output_per_1k=0.0200),
    "gemini-4-neon": ModelPricing(input_per_1k=0.0030, output_per_1k=0.0150),
    "gemini-4-hydrogen": ModelPricing(input_per_1k=0.0015, output_per_1k=0.0075),
    # No longer on Google's price list; last known prices.
    "gemini-1.5-pro": ModelPricing(input_per_1k=0.0035, output_per_1k=0.0105),
    "gemini-1.5-flash": ModelPricing(input_per_1k=0.000075, output_per_1k=0.00030),
}


class CostBudget(_StoredBudget):
    """Tracks USD spend per scope, given a per-model pricing table.

    Pricing missing for a requested model raises :class:`KeyError`. Every token
    is charged at the model's flat price: cache, batch, fast-mode and regional
    rates aren't modelled.
    """

    def __init__(
        self,
        limit_usd: float,
        pricing: Mapping[str, ModelPricing] | None = None,
        name: str = "cost-budget",
        store: CounterStore | None = None,
    ) -> None:
        if limit_usd <= 0:
            raise ValueError("limit_usd must be positive")
        self._limit = float(limit_usd)
        self._name = name
        self._pricing: dict[str, ModelPricing] = (
            dict(pricing) if pricing is not None else dict(DEFAULT_PRICING)
        )
        self._pricing_lock = threading.Lock()
        self._store: CounterStore = store or InMemoryCounterStore()

    @property
    def limit(self) -> float:
        return self._limit

    def register_pricing(self, model: str, pricing: ModelPricing) -> None:
        with self._pricing_lock:
            self._pricing[model] = pricing

    def _cost_of(self, model: str, input_tokens: int, output_tokens: int) -> float:
        try:
            rate = self._pricing[model]
        except KeyError as e:
            raise KeyError(
                f"no pricing registered for model {model!r}; call register_pricing()"
            ) from e
        return (input_tokens / 1000.0) * rate.input_per_1k + (
            output_tokens / 1000.0
        ) * rate.output_per_1k

    def charge(
        self,
        scope: str | None,
        model: str,
        input_tokens: int,
        output_tokens: int,
        *,
        preflight: bool = False,
    ) -> float:
        """Charge one call's cost against ``scope``. Returns new total in USD.

        Refused charges and ``preflight`` work as in :meth:`TokenBudget.charge`.
        """
        if not (input_tokens >= 0 and output_tokens >= 0):
            raise ValueError("token counts must be non-negative")
        cost = self._cost_of(model, input_tokens, output_tokens)
        return self._add(scope, cost, preflight)

    def consumed(self, scope: str | None) -> float:
        return float(self._store.get(self._key(scope)))

    def remaining(self, scope: str | None) -> float:
        return max(0.0, self._limit - self.consumed(scope) - self._overage(scope))


# ---------------------------------------------------------------------------
# Enforcers
# ---------------------------------------------------------------------------


def _check_scope_attr(scope_attr: str) -> str:
    """Reject a ``scope_attr`` that no context has.

    It would read as unset, and put every caller in one shared bucket.
    """
    known: set[str] = set()
    classes: list[type[Context]] = [Context]
    while classes:
        cls = classes.pop()
        known.update(f.name for f in fields(cls))
        classes.extend(cls.__subclasses__())
    known.discard("metadata")
    if scope_attr not in known:
        raise ValueError(
            f"unknown scope_attr {scope_attr!r}; expected a Context field: {sorted(known)}"
        )
    return scope_attr


class BudgetEnforcer(Enforcer):
    """Block when a budget is already exhausted for the request's scope.

    Reads the scope key from ``getattr(ctx, scope_attr)``; falls back to the
    string ``"default"``. Does not charge — pair with explicit ``budget.charge``
    after your LLM call returns.
    """

    def __init__(
        self,
        budget: Budget,
        scope_attr: str = "user_id",
        name: str | None = None,
    ) -> None:
        self._budget = budget
        self._scope_attr = _check_scope_attr(scope_attr)
        self._name = name or f"budget[{budget.name}]"

    @property
    def name(self) -> str:
        return self._name

    def decide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        scope = getattr(ctx, self._scope_attr, None) or "default"
        remaining = self._budget.remaining(scope)
        if remaining <= 0:
            return Decision(
                Action.BLOCK,
                payload,
                list(signals),
                reason=f"budget {self._budget.name!r} exhausted for {scope!r}",
                metadata={
                    "budget": self._budget.name,
                    "scope": scope,
                    "remaining": remaining,
                },
            )
        if signals:
            return Decision(Action.WARN, payload, list(signals))
        return Decision.allow(payload)

    async def adecide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        store = getattr(self._budget, "store", None)
        if store is None or isinstance(store, IN_MEMORY_STORES):
            return self.decide(payload, signals, ctx)
        import asyncio

        return await asyncio.to_thread(self.decide, payload, signals, ctx)


class RateLimiter:
    """Sliding-window rate limiter, backed by a pluggable :class:`WindowStore`.

    Defaults to :class:`InMemoryWindowStore`; swap in
    :class:`~soweak.storage.SqliteWindowStore` for restart-survival or a
    custom Redis-backed store for multi-host.
    """

    def __init__(
        self,
        requests_per_minute: int,
        store: WindowStore | None = None,
        window_seconds: float = 60.0,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._limit = requests_per_minute
        self._window = window_seconds
        self._store: WindowStore = store or InMemoryWindowStore()

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def store(self) -> WindowStore:
        return self._store

    def allow(self, scope: str) -> bool:
        now = time.time()
        # First check the count under the current window; only record when
        # there's room. This avoids inflating the bucket on rejected requests.
        if self._store.count(scope, now, self._window) >= self._limit:
            return False
        count = self._store.record(scope, now, self._window)
        return count <= self._limit


class RateLimitEnforcer(Enforcer):
    """Block when the caller's scope has used too many requests this window.

    A payload whose metadata has a truthy ``"part"`` (a later piece of a request
    scanned in pieces) or ``"partial"`` (a scan of an unfinished stream) belongs
    to a request that was counted already, so it is neither counted nor blocked.
    """

    def __init__(
        self,
        requests_per_minute: int,
        scope_attr: str = "user_id",
        name: str = "rate-limit",
        store: WindowStore | None = None,
        window_seconds: float = 60.0,
    ) -> None:
        self._limiter = RateLimiter(requests_per_minute, store=store, window_seconds=window_seconds)
        self._scope_attr = _check_scope_attr(scope_attr)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def limit(self) -> int:
        return self._limiter.limit

    def decide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        scope = getattr(ctx, self._scope_attr, None) or "default"
        already_counted = payload.metadata.get("part") or payload.metadata.get("partial")
        if not already_counted and not self._limiter.allow(scope):
            return Decision(
                Action.BLOCK,
                payload,
                list(signals),
                reason=f"rate limit {self._limiter.limit}/min exceeded for {scope!r}",
            )
        if signals:
            return Decision(Action.WARN, payload, list(signals))
        return Decision.allow(payload)

    async def adecide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        if isinstance(self._limiter.store, IN_MEMORY_STORES):
            return self.decide(payload, signals, ctx)
        import asyncio

        return await asyncio.to_thread(self.decide, payload, signals, ctx)


__all__ = [
    "Budget",
    "BudgetEnforcer",
    "BudgetExceededError",
    "CostBudget",
    "DEFAULT_PRICING",
    "ModelPricing",
    "RateLimitEnforcer",
    "RateLimiter",
    "TokenBudget",
]
