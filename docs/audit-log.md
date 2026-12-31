# Audit log

When somebody asks "was this blocked, and why?", you need a record. A pipeline with an audit log
writes one event for every check, also for those that passed.

```python
from soweak import Context, InMemoryAuditLog, Pipeline, PolicyBuilder, RedactEnforcer
from soweak.detectors import input_dlp_detector

audit = InMemoryAuditLog()  # keeps events in a list, for tests
policy = PolicyBuilder().on_input().detect(input_dlp_detector()).enforce(RedactEnforcer()).build()
pipeline = Pipeline(policy, audit=audit)

pipeline.check_input("Why does AKIAIOSFODNN7EXAMPLE get a 403?", Context(user_id="alice"))

[event] = audit.events
event.user_id, event.boundary.value, event.decision.action.value  # -> ('alice', 'input', 'redact')
event.signals[0].message  # -> 'AWS access key ID'
```

## In production

```python
from soweak import JsonLinesAuditLog

with JsonLinesAuditLog("/var/log/soweak.jsonl") as audit:
    pipeline = Pipeline(policy, audit=audit, on_error="block")
    serve(pipeline)
```

`JsonLinesAuditLog` appends one line of JSON for each event and is safe to use from several threads.
Close it when your app stops, or use `with`. It doesn't rotate the file.

An `AuditEvent` holds the time, `request_id`, `user_id`, `tenant_id`, `session_id`, the boundary, all
signals and the decision. The ids come from the `Context` that you pass; without one they are empty.
In the log a line looks like this, shortened:

```json
{"timestamp": "2026-12-30T09:12:44+00:00", "user_id": "alice", "boundary": "input",
 "signals": [{"category": "LLM02", "severity": "critical", "message": "AWS access key ID",
              "span": [9, 29], "matched_text": null, "matched_length": 20}],
 "decision": {"action": "redact", "reason": "redacted 1 match(es)"}}
```

**The matched text is left out**, because it is often the very secret that was removed. Pass
`record_matched_text=True` to keep it. `InMemoryAuditLog` keeps everything, and so does
`event.to_dict()`, unless you call it with `record_matched_text=False`.

## OpenTelemetry

```python
from soweak.observability import OpenTelemetryAuditLog

pipeline = Pipeline(policy, audit=OpenTelemetryAuditLog())  # pip install "soweak[otel]"
```

Each event becomes a span named `soweak.input`, `soweak.output` and so on, with an event for each
signal.

## Your own sink

```python
from soweak import AuditLog

class PrintAuditLog(AuditLog):
    def record(self, event):
        print(event.to_json(record_matched_text=False))
```

Override `arecord` too if you write with async code. By default an async pipeline calls `record` in a
worker thread.

## When something fails

- A detector or enforcer that raises is recorded as a block, with the type of the error but not its
  message, which could quote the text. Then the exception reaches you, or with `on_error="block"`
  you get a refusal.
- If the log itself can't be written, the exception reaches you. No check passes unrecorded.
- Calls to `@guarded_tool` and `@flow_tool` functions don't go through a pipeline. They report to the
  [`tool_audit_callback`](tools-and-agents.md#who-may-call-a-tool) of the context.
- `soweak` also has an ordinary Python logger with that name, for warnings such as a refused MCP tool.
