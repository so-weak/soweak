# Limits for agents

An agent that was tricked, or that is just wrong, can refund 5,000 dollars instead of 5, call
the same tool a thousand times, or start other agents without end. These three controls set
hard limits, whatever the model says:

- `ToolRule`: what a tool may be called with, and how often.
- `StepLimit`: how many steps a run may take, and how deep agents may start agents.
- `KillSwitch`: a person stops one agent, one tenant or everything, right now.

```python
from soweak import (
    BlockEnforcer, Context, KillSwitch, KillSwitchEnforcer, Pipeline, PolicyBuilder,
    StepLimit, ToolRule, ToolRuleDetector,
)

rules = [
    ToolRule("refund", {"amount": {"max": 100}, "currency": {"one_of": ["USD"]}}, max_calls=3),
    ToolRule("read_file", {"path": {"under": "/data"}}),
]
switch = KillSwitch()
policy = (
    PolicyBuilder()
    .on_tool_call("steps").enforce(StepLimit(max_steps=25))
    .on_tool_call("rules").detect(ToolRuleDetector(rules)).enforce(BlockEnforcer())
    .build()
)
pipeline = Pipeline(KillSwitchEnforcer(switch, agent="support-bot").protect(policy))

ctx = StepLimit.enter(Context(session_id="42"))  # where an agent starts

pipeline.check_tool_call("refund", {"amount": 20, "currency": "USD"}, ctx).blocked  # -> False
too_much = pipeline.check_tool_call("refund", {"amount": 500, "currency": "USD"}, ctx)
too_much.signals[0].message  # -> "argument 'amount' of tool 'refund' is above 100"
pipeline.check_tool_call("read_file", {"path": "/data/../etc/passwd"}, ctx).blocked  # -> True

stop = switch.stop("refunds the wrong orders", by="alice", agent="support-bot")
pipeline.check_input("Hello", ctx).reason  # -> "agent 'support-bot' is stopped: refunds the wrong orders"
switch.release(by="alice", agent="support-bot")  # -> True
```

The [wrapped clients](llm-clients.md) apply all of this to the tool calls that a model asks for.
For a function that no wrapper sees, use the decorator:

```python
from soweak import SecurityError, authorize, pipeline_tool

@pipeline_tool(pipeline)
def refund(amount, currency="USD"):
    return f"refunded {amount} {currency}"

with authorize(ctx):
    try:
        outcome = refund(5000)
    except SecurityError as error:
        outcome = error.signals[0].message

outcome  # -> "argument 'amount' of tool 'refund' is above 100"
```

## Conditions on an argument

| Condition | Accepts |
| --- | --- |
| `{"min": 1, "max": 100}` | a number in this range. `min` is 0 unless you set it |
| `{"one_of": ["USD", "EUR"]}` | exactly one of these |
| `{"matches": r"[A-Z]{2}\d{6}"}` | text that has this form from start to end |
| `{"max_length": 500}` | text up to this length; 1000 unless you set it |
| `{"under": "/data"}` | a whole path in this folder, after following links |
| `{"under": "/data", "relative": True}` | also `a.txt`, if your tool adds the folder |
| `{"matches": ..., "max_items": 5}` | a list; every item is checked |
| `{}` | anything |

- Types are exact: `"100"` and `True` aren't numbers.
- An argument with conditions must be there, unless it has `"optional": True`.
- An argument that isn't in the rule is refused. `other_args=True` allows it.
- `max_calls` counts for one `session_id`, over 24 hours. Without a `session_id` the call is refused.
- A tool without a rule passes. `ToolRuleDetector(rules, refuse_unlisted=True)` refuses it.

## Runs and steps

Call `StepLimit.enter(ctx)` where an agent starts, and pass on the context that it returns. An agent
that starts another one does the same with its own context: both then share the steps, and
`max_depth=` limits how deep this goes. A context that never went through `enter` is refused.
`max_repeats=3` also ends a run that makes the same call with the same arguments over and over.

## A stop that reaches every process

By default a stop is known in one process. With a file, an operator can stop the app from a shell:

```python
from soweak import SqliteCounterStore

switch = KillSwitch(SqliteCounterStore("/var/lib/app/stop.db"))
switch.stop("leaks data", by="alice", tenant="acme")
```

Without `agent=` or `tenant=` everything stops. If the file can't be read, everything is stopped too.
Keep it where the agent's own tools can't write. If one pipeline serves several agents, put the name of
each in `Context(metadata={"agent_id": ...})`.

## In a policy file

```yaml
version: 1
rules:
  - name: stop
    boundary: input
    enforcer: {type: kill_switch, path: stop.db, agent: support-bot}
  - name: stop-tools
    boundary: tool_call
    enforcer: {type: kill_switch, path: stop.db, agent: support-bot}
  - name: steps
    boundary: tool_call
    enforcer: {type: step_limit, max_steps: 25}
  - name: refunds
    boundary: tool_call
    detectors:
      - type: tool_rules
        refuse_unlisted: true
        tools:
          refund: {args: {amount: {max: 100}}, max_calls: 3}
    enforcer: {type: block}
```

A stop works only at the boundaries that have the rule. In Python, `protect()` adds it to all of them.

## Limits

- A rule sees what a tool is asked, not what the tool does with it.
- Nothing here interrupts a tool that is already running. A stop takes effect at the next check: the next
  call, or the next piece of a stream.
- A stop for a tenant can't match a request without a `tenant_id`.
- A call that two layers check, such as a wrapped client and `pipeline_tool`, counts twice.
- Limits don't replace the checks in your own backend. The refund service should refuse 5,000 dollars too.
