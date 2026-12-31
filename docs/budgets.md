# Budgets and rate limits

One user, one loop or one stolen key can run up your bill in an hour. A budget caps what
each user may spend, and a rate limit caps how often they may ask.

```python
from soweak import (
    BudgetEnforcer, BudgetExceededError, Context, Pipeline, PolicyBuilder, RateLimitEnforcer,
    TokenBudget,
)

tokens = TokenBudget(limit=100_000)  # for each user
pipeline = Pipeline(
    PolicyBuilder()
    .on_input("rate-limit").enforce(RateLimitEnforcer(requests_per_minute=30))
    .on_input("budget").enforce(BudgetEnforcer(tokens, scope_attr="user_id"))
    .build()
)
alice = Context(user_id="alice")

pipeline.check_input("Hello", alice).blocked  # -> False
tokens.charge(scope="alice", tokens=60_000)  # -> 60000
tokens.remaining("alice")  # -> 40000

try:
    tokens.charge(scope="alice", tokens=60_000)  # the call that crossed the limit
except BudgetExceededError as error:
    print(error)

pipeline.check_input("Hello again", alice).reason  # -> "budget 'token-budget' exhausted for 'alice'"
pipeline.check_input("Hello", Context(user_id="bob")).blocked  # -> False
```

The pattern is always the same: the enforcer checks before the call, and you charge after it,
with the number that the provider reports (`reply.usage.total_tokens` for OpenAI chat). soweak
doesn't charge by itself, also not in a wrapped client.

The charge that crosses the limit raises, because those tokens are spent already. From then on
the budget is closed until you call `tokens.reset("alice")`, or `tokens.reset()` for everybody.
There is no daily or monthly reset: call it from your own scheduler.

To ask before you spend, use `tokens.charge("alice", 5_000, preflight=True)`. If that doesn't
fit, it raises and changes nothing.

## Dollars instead of tokens

```python
from soweak import CostBudget, ModelPricing

cost = CostBudget(limit_usd=5.0, pricing={"my-model": ModelPricing(input_per_1k=0.01, output_per_1k=0.03)})
cost.charge("alice", "my-model", input_tokens=1000, output_tokens=1000)  # -> 0.04
```

Without `pricing=` you get list prices for some common models, read on 30 December 2026
(`soweak.budget.DEFAULT_PRICING`). Prices change, so pass your own for anything you bill on. A
model without a price raises `KeyError`; it is never free. Cache, batch and regional rates
aren't modelled.

`BudgetEnforcer` takes both, and any object with `name`, `consumed`, `remaining` and `reset`
(the `Budget` protocol).

## Who is counted

`scope_attr` names the field of `Context` to count by: `user_id` (the default), `tenant_id`,
`session_id` or `request_id`. A misspelled one is an error. Callers without a value share one
budget named `"default"`.

`RateLimiter(requests_per_minute=30).allow("alice")` returns `True` or `False` for use outside a
policy. `window_seconds=` changes the window of both. Requests that a wrapped client scans in
several pieces count once.

## Keep the counts

By default, counts live in memory: they are lost on restart, and each process has its own. The
SQLite stores survive a restart and are shared by the processes of one machine:

```python
from soweak import SqliteCounterStore, SqliteWindowStore

tokens = TokenBudget(limit=100_000, store=SqliteCounterStore("/var/lib/soweak/budget.db"))
limit = RateLimitEnforcer(requests_per_minute=30, store=SqliteWindowStore("/var/lib/soweak/rate.db"))
```

Close them with `store.close()`, or open them in a `with` block. Budgets in one store are told
apart by `name=`. `@guarded_tool` takes a window store as `rate_limit_store=`.

For several machines, write a `CounterStore` and a `WindowStore` for your own database. Each has a
few small methods; `InMemoryCounterStore` and `InMemoryWindowStore` are the models to copy. `add`
must check the limit and add in one step, or two requests at once can both pass. Implement
`reset_prefix` too: without it, `reset()` clears the whole store.

## A model that repeats itself

`RepetitionDetector` finds a reply that is stuck in a loop. On a stream it stops the reply early:

```python
from soweak import BlockEnforcer, RepetitionDetector

loops = Pipeline(PolicyBuilder().on_output().detect(RepetitionDetector()).enforce(BlockEnforcer()).build())
loops.check_output("I am sorry. " * 60).blocked  # -> True
```

## Limits

- The last call can go over the limit: its size is known only afterwards. Also set the
  provider's own limit for output tokens.
- Requests that run at the same time all pass the check before the first is charged.
- This is not a limit at the edge of your network. Keep the one in your gateway.
