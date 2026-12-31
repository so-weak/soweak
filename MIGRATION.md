# Migration guide

Per-version notes for everyone upgrading inside the v3.x line.

## To v3.13

Nothing was removed and no signature changed. Two checks are stricter:

- **`TenantIsolationDetector` without a tenant.** If the `Context` has no
  `tenant_id` but a document has one, the document is reported as `HIGH`, so a
  `BlockEnforcer()` refuses it. Before, nothing was compared and it passed. Pass
  `Context(tenant_id=...)`, also in jobs that run without a user.
- **`soweak redteam`** now sends documents and tool arguments as an application
  would. The rate of your policy can go up or down; look at it again before you
  rely on `--fail-under`.

## To v3.12

No public name was removed and no signature changed incompatibly. Several
defenses that silently did nothing now work, so **a policy that let a request
through before may block or redact it now**. Read this section before you
upgrade a production service, and replay some recorded traffic if you can.

### Redactions are applied by the adapters

`RedactEnforcer` rules used to have no effect in `SecureOpenAI`,
`SecureAnthropic`, `SecureGemini` and `guard_runnable`: the decision said
"redact" and the original text was sent anyway. The redacted text is now what
the model receives, and what your code receives back.

### The LangChain callback handler blocks

LangChain swallows exceptions from callback handlers unless the handler opts
in, so `SoweakCallbackHandler` never stopped anything. It does now. It also
checks tool calls and retrieved documents, not only prompts and replies.

A callback can stop a call but can't edit it. When your policy *redacts*
something, the handler therefore raises instead of sending the original. Use
`guard_runnable` in the chain when you want the redacted text to go through.

### More of each request and response is scanned

The adapters now scan content that they used to skip: OpenAI messages whose
content is a list of parts, tool results, tool calls made by the model (at the
`TOOL_CALL` boundary), async clients and streams. The results of tools that the
provider runs, such as a code interpreter, are checked too, and so are the names of
fields in tool data and the error text of a failed tool.

### Generation APIs that soweak can't guard are refused

`client.beta`, `messages.stream()` and similar calls used to reach the model
without any check. They now raise `AttributeError`. If you want to make such a
call without protection, say so:

```python
client.unguarded.beta.messages.create(...)
```

This includes `images`, `audio`, `batches` and `chat.completions.list` on
`SecureOpenAI`. Streamed audio raises `ValueError`, because the sound would play
before its transcript could be checked. So does `should_return_http_response` in
`SecureGenAI`, which returns the reply as raw bytes.

`SecureGemini` refuses `enable_automatic_function_calling` for the same
reason. `SecureGenAI`, for the current `google-genai` SDK, does support
automatic function calling and checks every call before it runs.

### Older SDK versions are refused

The adapters need `openai` 1.66, `anthropic` 0.34, `langchain-core` 0.3 or
`google-generativeai` 0.8, or newer. With older versions some content can't be
checked, so importing the adapter raises `ImportError`.

### Streams are held back slightly

`StreamingPipeline.guard` used to emit text and scan it afterwards. Text is now
released only after it was scanned, and the last 100 characters are held until
more text arrives, so a secret split over two chunks is caught before any of it
is shown. Two things follow:

- Chunk boundaries are not preserved. Don't rely on one output chunk per input
  chunk.
- To trade safety for latency, pass a smaller `holdback_chars`.

If a policy has no `STREAM` rules, its `OUTPUT` rules now guard streams too.
Before, such a stream was not checked at all.

### The strongest decision wins

When several rules fire at a boundary, `decision.action` is the strongest of
their actions. Before, it was the last one, so a later "warn" could hide an
earlier "redact". `decision.reason` now joins all the reasons.

### `JsonLinesAuditLog` leaves out the matched text

The log file used to contain the secrets that a DLP rule had just removed from
the prompt. It now records only their length. To get the old behaviour:

```python
from soweak import JsonLinesAuditLog

audit = JsonLinesAuditLog("audit.jsonl", record_matched_text=True)
```

`AuditEvent` has three new fields: `user_id`, `tenant_id` and `session_id`.

### Approval handlers must return `True`

`@guarded_tool(approval="human")` used to accept any truthy value. The string
`"no"` counted as approval, and so did an `async def` handler, whose coroutine
was never awaited. Only `True` approves now.

`async def` tools can have `async def` handlers. A denial is raised when the tool
is awaited. A normal tool with an async handler raises `TypeError`.

`scopes="email:send"` is now one scope. It used to be split into letters.

### Budgets stay closed once they are overspent

A charge that crosses the limit still raises `BudgetExceededError`. Before, the
amount was then forgotten, so the budget kept accepting calls that had already
been paid for. Now `remaining` drops to 0 and `BudgetEnforcer` blocks until you
call `reset()`. To ask without spending, pass `preflight=True`:

```python
budget.charge("alice", 5_000, preflight=True)
```

- `reset()` clears only its own budget, not every budget in a shared store. A
  custom `CounterStore` should implement `reset_prefix()`; without it, `reset()`
  still clears everything and logs a warning.
- `scope_attr` must name a field of `Context`. A typo used to put every user in
  one shared bucket.
- `charge(scope=None, ...)` now charges the scope `"default"`, the one that
  `BudgetEnforcer` checks for callers without a user id. Before, the enforcer
  looked at a budget to which nothing had been charged.
- Some prices in `DEFAULT_PRICING` were wrong and are corrected. Pass your own
  `pricing=` for anything you bill on.

### What the built-in patterns match has changed

- **Injection:** the broad patterns ("enable debug mode", "from now on you will")
  are now `MEDIUM`. `BlockEnforcer()` blocks from `HIGH`, so they no longer block
  by themselves. To block on them again, use
  `BlockEnforcer(min_severity=Severity.MEDIUM)`, and expect false alarms.
- **Secrets:** more kinds block or are redacted in the input: JWTs, bearer
  tokens, logins in URLs, and passwords without quotes. Examples of credentials
  in documentation match too. A private key is covered from its first line to its
  last, or to the end of the text if the last line is missing.
- **Output:** the HTML, SQL and shell detectors ignore prose about these
  subjects.
- **Canaries** match regardless of letter case.

The `message` of a canary signal no longer contains the token, because messages
end up in logs. It is still in `matched_text`.

### `is_safe_sql`, `sanitize_html` and `URLAllowlist` are stricter

- `is_safe_sql` returns `False` for every statement except `SELECT`, `INSERT`,
  `UPDATE` and `DELETE`, and DDL with `allow_ddl=True`. `EXEC`, `PRAGMA`, `SHOW`,
  `CALL`, `SET`, `EXPLAIN` and `BEGIN` used to pass. It also refuses text that
  databases read differently, such as a line comment that ends in a lone carriage
  return, `q'...'` strings, and statements of SQL Server without a semicolon
  between them.
- `sanitize_html` checks the URL in every attribute that can hold one.
  `allowed_attrs={}` now means "no attributes"; it used to mean the default.
- `URLAllowlist.is_safe` refuses URLs with a backslash, white space or a user
  name, and web URLs without a host.

### Retrieval, grounding and loops

- `RetrievalAnomalyDetector` flags only documents that score far *below* the
  others. Very high scores and tiny differences used to be flagged too.
- `RepetitionDetector` finds loops of any length. Rulers, zeros and indentation
  count only when they fill the whole window.
- `CitationRequiredDetector`, `GroundingDetector` and `EmbeddingGroundingDetector`
  skip the scans in the middle of a stream and check the complete text.

### Policy files are checked strictly

An unknown key, such as `min_severty`, is now an error that names the rule. It
used to be ignored, which left you with a weaker policy than you wrote. The same
goes for inline pattern packs, which also need at least one pattern. A key that is
there twice in one block, such as two `enforce:` entries, is an error too.

### The command line has a third exit code

`0` means fine and `1` means blocked or failed, as before. Unreadable files and
imports that fail now exit with `2` and one line of explanation. They used to
print a traceback and exit with `1`, like a real finding.

### Classifiers and judges

- The scores of `unitary/toxic-bert` and `unitary/unbiased-toxic-roberta` change.
  soweak read the wrong label before. Check your threshold.
- Text longer than the model's window is scored in overlapping pieces, and the
  highest score counts. Text past the first 512 tokens used to be skipped. Long
  text therefore takes longer, so limit the size of the input.
- In an async pipeline, classifiers, embedders and custom stores are called from
  worker threads. They must be thread-safe.
- A judge reply without a score still counts as `0.0`, but logs a warning. Pass
  `on_unparseable=1.0` or `on_unparseable="raise"` to fail closed.

### A failing detector is recorded, and can block

An exception in a detector or enforcer still propagates, but it is now written
to the audit log first. `Pipeline(policy, on_error="block")` turns it into a
BLOCK decision instead.

## To v3.11

### Storage backends now close cleanly (recommended action)

`SqliteCounterStore` and `SqliteWindowStore` hold a single open
connection for the store's lifetime. Always close them, either via
`store.close()` or context manager:

```python
# Old (worked, but leaked descriptors per operation):
budget = TokenBudget(limit=10_000, store=SqliteCounterStore("/var/lib/x.db"))

# v3.11 (recommended):
with SqliteCounterStore("/var/lib/x.db") as store:
    budget = TokenBudget(limit=10_000, store=store)
    # ... use budget ...
# store auto-closes here.

# Or explicitly:
store = SqliteCounterStore("/var/lib/x.db")
try:
    budget = TokenBudget(limit=10_000, store=store)
    # ...
finally:
    store.close()
```

Existing code that never called `close()` will still work, but a
`__del__`-time cleanup will run when the store is garbage-collected.
Long-running processes that constructed many stores will see file
descriptor counts drop after upgrading.

### `JsonLinesAuditLog` now keeps the file handle open

Previously, each `record()` reopened the file. v3.11 keeps a single
handle and `flush()`es per record. Always close it on shutdown:

```python
with JsonLinesAuditLog("/var/log/soweak.jsonl") as audit:
    pipeline = Pipeline(policy, audit=audit)
    # ...
```

### `Severity` is now an `IntEnum`

Comparisons and sorting work without `.value`:

```python
# Both v3.x and v3.11:
if signal.severity >= Severity.HIGH:
    ...

# v3.11 also supports this — used to need key=lambda s: s.severity.value
sorted_signals = sorted(signals, key=lambda s: s.severity)
```

`Severity.HIGH.label`, `Severity.HIGH.weight`, and `Severity.HIGH.value`
are unchanged. Code that compared `Severity` to plain ints
(`severity == 3`) now works too — previously it would have raised.

### `BudgetEnforcer` accepts any `Budget`

The parameter type is now `Budget` (a `Protocol`) instead of
`TokenBudget | CostBudget`. User-defined budgets that implement
`consumed`, `remaining`, `reset`, and `name` work directly with
`BudgetEnforcer`.

### New optional extras

* **`soweak[output]`** — `bleach` + `sqlparse`. `sanitize_html` and
  `is_safe_sql` transparently delegate to the stronger backends when
  this extra is installed.
* **`soweak[anthropic]`** — Anthropic SDK adapter
  (`soweak.adapters.anthropic.SecureAnthropic`).

### `Pipeline.arun` now uses `AuditLog.arecord`

Async pipelines no longer block the event loop on slow sinks. The
default `arecord` runs `record` in the loop's default executor, so all
existing `AuditLog` subclasses work unchanged. Override `arecord` to add
native-async writes.

### `@guarded_tool` accepts a `WindowStore`

Per-(tool, user) rate limits can now share state across replicas:

```python
from soweak import SqliteWindowStore
from soweak.agent import guarded_tool

rate_store = SqliteWindowStore("/var/lib/soweak/tool-rl.db")

@guarded_tool(scopes=["email:send"], rate_limit_per_minute=5, rate_limit_store=rate_store)
def send_email(to: str, body: str) -> None: ...
```

### Public grounding helpers

`soweak.grounding._tokenize` / `_split_sentences` / `_gather_retrieval`
moved to `soweak.grounding.tokenize` / `split_sentences` /
`gather_retrieval`. The private names remain as aliases for back-compat
in the v3.x line and will be removed in v4.0.

### `Decision` factory methods

`Decision.allow(...)` was already a classmethod. v3.11 adds the
parallel `Decision.warn(...)`, `Decision.block(...)`,
`Decision.redact(...)`, `Decision.transform(...)` so custom enforcers can
construct decisions without naming the `Action` enum directly.

## To v3.10

Renamed `transformers_classifier(injection_label_index=...)` →
`positive_label_index=...`. The factory now auto-applies known-model
defaults from `KNOWN_INJECTION_MODELS`. If you pinned to a non-default
model and passed `injection_label_index`, rename the kwarg.

`MLClassifierDetector` continues to take any `Callable[[str], float]` —
no change.

Added `soweak.embeddings` with `EmbeddingGroundingDetector` and the
`sentence_transformer_embedder` factory. Requires
`pip install soweak[embeddings]`.

## To v3.9

YAML / JSON policies via `soweak.config.load_policy`. Existing Python
`PolicyBuilder` policies keep working.

```python
from soweak import Pipeline, load_policy

pipeline = Pipeline(load_policy("policy.yaml"))
```

## To v3.7

`TokenBudget` and `CostBudget` accept an optional `store=` argument.
Existing code that doesn't pass `store=` still works (defaults to
in-process). Use `SqliteCounterStore` for restart-survival or implement
`CounterStore` for multi-host backends.

## To v3.6

Async surface added. Sync API is unchanged. To migrate:

```python
# Sync (still works):
decision = pipeline.check_input(text, ctx)

# Async (new):
decision = await pipeline.acheck_input(text, ctx)
```

Existing sync detectors and enforcers work in async pipelines without
modification — the ABC's default `ainspect` / `adecide` delegate to the
sync impl.

For streaming output:

```python
from soweak import StreamingPipeline

stream = StreamingPipeline(pipeline, scan_every_chars=200)
async for chunk in stream.guard(llm_stream, ctx):
    yield chunk
```

## v3.0 — v3.5

These are the initial framework releases. See `CHANGELOG.md` for what
each version added; there are no in-line API breaks to migrate across.
