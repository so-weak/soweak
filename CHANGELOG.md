# Changelog

All notable changes to soweak are documented here. The project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) and the format of
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [3.13.0] — 2026-12-31

soweak now covers agents and MCP too: the OWASP Agentic Top 10 and MCP Top 10,
next to the LLM Top 10. [`docs/owasp-coverage.md`](docs/owasp-coverage.md) says
for each of the 30 risks what soweak does and what is left for you. Still no
required dependency. Two checks are stricter: see [`MIGRATION.md`](MIGRATION.md).

### Added

- **Limits for agents.** `ToolRule` says what a tool may be called with ("refund
  at most 100 dollars") and how often. `StepLimit` ends a run that loops or that
  starts agents without end. `KillSwitch` stops one agent, one tenant or
  everything, across processes. `pipeline_tool` puts the rules on a function
  that no adapter sees. In policy files: `tool_rules`, `step_limit`,
  `kill_switch`. ([guide](docs/agent-limits.md))
- **`soweak.fetch.SafeFetcher`** opens URLs that a model chose, on public
  addresses only: no cloud metadata, no localhost, no DNS rebinding, every
  redirect checked. ([guide](docs/fetching-urls.md))
- **`MemoryGuard`** signs what an agent remembers, and leaves out changed,
  foreign, expired or less trusted entries on read. `MessageSigner` and
  `MessageVerifier` do the same for messages between agents, and refuse replays.
  ([guide](docs/memory-and-messages.md))
- **`soweak audit project`** checks a repository before a coding agent opens it:
  hidden or hostile instructions in `AGENTS.md`, rules and skills, and MCP
  configs with secrets in them, unknown servers or no fixed version.
  **`soweak audit packages`** finds dependencies that look like another package
  or, with `--online`, that don't exist. ([guide](docs/project-scan.md))
- **`soweak test`** attacks your own policy, tools and MCP lock, offline, and
  reports by risk what was caught, missed and wrongly blocked, also as JUnit XML.
  **`soweak aisvs`** prints what soweak has for each requirement of the OWASP
  AISVS 1.01. `soweak.risks` has the 30 risks as data.
- **Benchmarks for attacks hidden in tool results** (InjecAgent, AgentDojo), and
  examples for garak, PyRIT and promptfoo. They are in the repository, not in
  the package. With an agent that obeys every hidden instruction, the data-flow
  rules cut the attacks that work on AgentDojo from 615 to 117 of 629; the
  patterns stop none. ([results](docs/detection-results.md))
- `output_shell_detector` finds shells opened through `/dev/tcp`.

### Changed

- **`TenantIsolationDetector` reports a tenant's document when the request has no
  tenant.** It used to check nothing then.
- **`soweak redteam` sends real documents and tool arguments** for probes at
  those boundaries. Rules that read them, such as `IndirectInjectionDetector`,
  were never tried, so rates can change.

### Fixed

- **`McpGuard` and `soweak audit mcp` missed text hidden in a run of zero-width
  joiners.** They are accepted only where a script or an emoji needs one.

## [3.12.1] — 2026-12-31

New documentation and a faster import. Nothing you call has changed.

### Changed

- **The README is one page now**, with one short guide per topic in
  [`docs/`](docs/README.md). Tests run the samples and check that every public
  name, policy type and command is documented.
- **`import soweak` takes a third to a half less time.** `bleach`, `sqlparse`, `sqlite3`
  and `asyncio` load when a feature needs them, not at import.
- CI fails if the wheel grows beyond 300 KB (it has about 185 KB) or requires
  another package.

### Fixed

- The threat model listed `ProvenanceDetector` as enforced. Its signals are
  `MEDIUM`, so a plain `BlockEnforcer()` only warns about them.

## [3.12.0] — 2026-12-30

A security release. A review found that several documented defenses did not
work in practice. They are fixed here, with tests that run the real SDKs.
**Read [`MIGRATION.md`](MIGRATION.md) before you upgrade:** no API was removed,
but requests that used to slip through may now be blocked or redacted.

### Security

- **Adapters ignored redactions.** `RedactEnforcer` and `TransformEnforcer`
  decisions had no effect in the OpenAI, Anthropic, Gemini and LangChain
  adapters. The original text was sent to the model and returned to the caller.
- **`SoweakCallbackHandler` never blocked.** LangChain logged the exception and
  carried on.
- **Async clients and streams were not scanned.** With `AsyncOpenAI`,
  `AsyncAnthropic` or `stream=True`, output reached the caller unchecked.
- **Tool calls, tool results and multi-part messages were not scanned** by the
  adapters. That includes shell commands, patches, custom tools and MCP
  approvals of the Responses API, prompt template variables, and transcripts of
  spoken replies.
- **Overlapping matches leaked.** When two detectors matched overlapping spans,
  `RedactEnforcer` could leave part of the secret in the text.
- **Redacting documents and tool arguments had no effect.** Only the joined text
  was rewritten, not the documents or arguments your code goes on to use.
- **Streams were scanned after the text was emitted.** A secret split over two
  chunks was shown in full. Redact rules had no effect on streams, and a policy
  without `STREAM` rules left them unguarded.
- **Audit files contained the secrets** that had just been redacted.
- **Exceptions in a detector left no audit record.**
- **An `async def` approval handler approved every call**, and any truthy return
  value counted as approval.
- **An overspent budget kept accepting calls**, because the charge that crossed
  the limit was forgotten. Callers without a user id were charged to one budget
  and checked against another.
- **Rate limits put every user in one bucket** when `scope_attr` was misspelled.
- **Mistakes in a policy file were ignored**, which left a weaker policy. That
  includes a key that is there twice, where the last one silently won.
- **Text past the 512th token was not seen by classifiers**, and two toxicity
  models were read at the wrong label.
- **`soweak audit deps` missed blocked packages** whose name was written with a
  different separator (`foo_bar` and `foo-bar`).
- **Disguised text went unseen.** Invisible characters, look-alike letters, HTML
  entities, base64 and percent-encoding hid an injection or a canary.
- **Eleven patterns could be stalled** for more than two seconds by a 100 KB
  text written for that purpose. The slowest now takes 0.2 seconds.
- **`sanitize_html` let script URLs through** when the scheme contained a tab, or
  in attributes such as `formaction` and `xlink:href`.
- **`is_safe_sql` accepted** `EXEC`, `PRAGMA`, `ATTACH`, `COPY`, `pg_sleep()`,
  `load_file()` and conditions like `OR 2=2`. It also missed statements that only
  one database sees, because databases read comments and quotes differently.
- **`URLAllowlist` accepted URLs that browsers read differently**, such as those
  with a backslash or a user name.
- **Private keys were not redacted.** Only the header was, and the most common
  one, `BEGIN PRIVATE KEY`, wasn't recognised at all.

### Added

- **Data-flow control for agents** (`soweak.flow`). A `FlowSession` records what
  a conversation has read. `FlowDetector` and `@flow_tool` then refuse a tool that
  can send data out once the conversation holds both untrusted and private data,
  and refuse addresses or URLs that were copied from untrusted text.
- **Link guard** (`soweak.egress`). `link_guard_enforcer` and
  `MarkdownLinkDetector` stop replies from leaking data through links and images
  that point off your allowlist, also in streams.
- **MCP guard** (`soweak.mcp`). `McpGuard` wraps a client session, leaves out
  poisoned or changed tools, and checks calls and results. `scan_tools`,
  `pin_tools`, `verify_tools` and `soweak audit mcp` do the review and pinning.
- **`SecureGenAI`** for the current `google-genai` SDK: `generate_content`,
  streams, chats and their async versions. Tools that the SDK calls by itself
  are checked before they run. Install with `pip install "soweak[genai]"`.
- **`SecureOpenAI`** and **`SecureAnthropic`** accept async clients, `stream=True`,
  `parse()`, and for OpenAI the Responses API.
- **`context=`** on every adapter, and `soweak_context=` on a single call, so
  that per-user budgets, rate limits and audit records work through them.
- **`client.unguarded`** for the original client. Generation APIs that soweak
  does not guard are refused instead of passed through silently.
- **`Pipeline(on_error="block")`** to fail closed when a detector raises.
- **`StreamingPipeline.guard_sync`** for ordinary iterators, and
  `holdback_chars`.
- **`guard_runnable`** accepts messages, prompt values, documents, lists and
  dicts, not only strings.
- **`OwaspCategory.id_2026`** maps each category to the
  [OWASP LLM Top 10 2026](https://genai.owasp.org/llm-top-10/).
- **`@guarded_tool`** works on `async def` tools, with async approval handlers.
- **`charge(..., preflight=True)`** checks a budget without spending from it.
- **Policy files** can use the `flow` and `markdown_links` detectors and the
  `link_guard`, `html_sanitizer` and `rate_limit` enforcers.
  `soweak.config.from_spec` turns your own class into a policy type.
- **`soweak scan --policy FILE`** and **`soweak redteam --policy FILE`** read
  YAML and JSON policies, and `redteam --fail-under` makes it usable in CI.
- **`llm_judge_classifier(on_unparseable=...)`** decides what a reply without a
  score means.
- **More secrets are recognised:** GitLab, Hugging Face, npm and SendGrid tokens,
  Slack webhooks, JWTs and bearer tokens in the input, unquoted passwords and
  logins in URLs.
- **Injection patterns in German, Spanish, French, Portuguese, Italian, Russian
  and Chinese** for the most common request, to ignore the instructions.
- **`soweak.normalize`** undoes the disguises for your own detectors, and
  `PatternPack(normalize=True)` or `normalize: true` in a policy file does it for
  your own patterns.
- **`Pattern(validator=...)`** checks a match with a function. Card numbers now
  have to pass their check digit.
- **`benchmarks/run.py`** measures detection on public datasets. See the README
  for the results.
- `SecurityError` can be imported from `soweak`.
- `AuditEvent` records `user_id`, `tenant_id` and `session_id`.

### Changed

- **Fewer harmless prompts are blocked.** Broad injection patterns are now
  `MEDIUM`, so they don't block by default. On our own 62 harmless prompts false
  alarms fell from 30 to 1, while 43 instead of 18 of 61 attacks are caught.
- **The HTML, SQL and shell detectors look for code, not words.** Text about
  JavaScript or "how to grant access" no longer counts.
- `is_safe_sql` accepts only `SELECT`, `INSERT`, `UPDATE` and `DELETE`, and
  ignores what stands inside strings and comments.
- `RetrievalAnomalyDetector` flags only scores that are too low.
- `RepetitionDetector` finds loops of any length, and leaves tables, rulers and
  zeros alone.
- When several rules fire, the strongest action is reported, with all reasons.
- Scanning a long stream takes time proportional to its length. It used to grow
  with the square of the length.
- The citation and grounding detectors wait for the end of a stream.
- A key or token that is longer than the hold-back is kept back whole, so it is
  redacted instead of being shown in part.
- `soweak` exits with `2` for unreadable files and failed imports.
- `soweak scan NAME` says on stderr that it scanned the text and not the file, when
  a file with that name exists.
- `DEFAULT_PRICING` was checked against the vendors' price lists on 30 December
  2026.
- Minimum SDK versions, each tested: `openai` 1.66, `langchain-core` 0.3,
  `google-generativeai` 0.8. `anthropic` stays at 0.34. An older SDK is refused
  on import; with `openai` 1.0, for example, tool calls went unchecked.

### Packaging

- The release workflow runs the tests, types and lint, and checks that the tag
  matches the package version, before anything is published.
- CI also tests the package without any optional dependency, and runs the
  OpenTelemetry tests, which had always been skipped.
- Project links point to the repository's current address.

## [3.11.0] — 2026-05-12

Production-hardening release. Closes every blocking / production-gap
issue identified in the v3.10 internal review. CI-ready, mypy-clean,
ResourceWarning-free.

### Added

- **Anthropic adapter** — `soweak.adapters.anthropic.SecureAnthropic`
  wraps the official `anthropic` client. Install with
  `pip install soweak[anthropic]`. Runnable example in
  `examples/anthropic_example.py`. Closes the README claim of "Anthropic
  support" that v3.10 made but did not deliver.
- **`[output]` extras** — installs `bleach` + `sqlparse`. When present,
  `sanitize_html` delegates to `bleach` (charset-aware, mutation-XSS
  resistant) and `is_safe_sql` delegates to `sqlparse` (real SQL
  grammar). Behaviour is transparent: callers don't change anything;
  the optional path runs silently when the deps are installed.
- **Library logger** — `logging.getLogger("soweak")` is created at
  import with a `NullHandler` per stdlib best practice. Callers
  configure handlers as they see fit.
- **`Budget` protocol** — `runtime_checkable` `Protocol` shared by
  `TokenBudget`, `CostBudget`, and any user-defined budget.
  `BudgetEnforcer` types its `budget` parameter against the protocol
  so custom budgets compose cleanly.
- **`PatternPack.require_version("MAJOR.MINOR")`** — callers can pin
  pack version requirements (raises `ValueError` if older).
- **`Decision` factory methods** — `Decision.warn(...)`,
  `Decision.block(...)`, `Decision.redact(...)`,
  `Decision.transform(...)` round out `Decision.allow(...)` so custom
  enforcers don't need to name `Action` constants directly.
- **`gather_retrieval()`, `split_sentences()`, `tokenize()`** — promoted
  from private helpers in `soweak.grounding` to public API. Aliases for
  the underscored names remain for back-compat in the v3.x line.
- **`@guarded_tool(rate_limit_store=..., rate_limit_window_seconds=...)`**
  — per-tool rate limits now share state with the framework's
  `WindowStore` infrastructure. Pass `SqliteWindowStore` (or any
  custom backend) for multi-replica deployments.
- **`AuditLog.arecord()`** — async path on the audit-log ABC. Default
  runs sync `record()` in the loop's default executor so blocking
  sinks don't stall `Pipeline.arun`.
- **Numpy fast-path in `cosine_similarity()`** — uses numpy when
  available, falls back to pure Python. No new required dependency.
- **`transformers_classifier(...).warmup()`** — pre-runs one inference
  so the first real call doesn't take the cold-start hit. Attached to
  the returned callable.
- **i18n-friendly grounding tokenizer** — handles CJK, Cyrillic,
  Arabic, Urdu. `split_sentences()` recognises Unicode terminators
  (`。 ! ? ؟ ۔`) including for scripts that don't use whitespace
  between sentences.
- **6 new test modules** (456 tests total, ↑ 138):
  - `test_adapters.py` — mock-based adapter tests for all four SDKs
    (OpenAI, Anthropic, Gemini, LangChain). Adapter coverage went from
    0% to fully exercised.
  - `test_robustness.py` — ReDoS guard (every pack handles 10K-char
    adversarial inputs in < 1.5s), i18n tokenizer tests, pack version
    validation.
  - `test_cli_errors.py` — CLI error-path coverage (bad model specs,
    missing files, wrong policy types, etc.).
  - `test_config_errors.py` — `build_policy` error-message coverage.
  - Concurrency tests in `test_storage.py` — 8-thread hammer against
    `TokenBudget.charge` and `RateLimiter.allow` verifies the
    atomicity claim.
- **`SECURITY.md`** — vulnerability disclosure policy with response
  SLAs.
- **`THREAT_MODEL.md`** — explicit in-scope / out-of-scope list, per
  OWASP category, plus operating assumptions and known limitations.
- **`MIGRATION.md`** — version-to-version upgrade notes for v3.6+.
- **`.github/workflows/ci.yml`** — pytest matrix across Python
  3.10/3.11/3.12/3.13 plus mypy, ruff, twine check.
- **`.github/workflows/release.yml`** — tag-triggered TestPyPI / PyPI
  release.
- **`.github/ISSUE_TEMPLATE/`** + **`PULL_REQUEST_TEMPLATE.md`** — bug
  report, feature request, and PR templates.

### Fixed

- **SQLite stores no longer leak connections.** `SqliteCounterStore`
  and `SqliteWindowStore` hold one connection for the store's lifetime,
  lock-serialised, with explicit `close()` and context-manager
  protocol. Previously, every operation opened a new connection and
  Python 3.13's `sqlite3` context-manager semantics meant the
  connections were never closed (just committed). Under load this
  exhausted file descriptors. Fix verified by running the test suite
  under `pytest -W error::ResourceWarning`.
- **`JsonLinesAuditLog` no longer reopens its file per record.** Holds
  the file handle open for the log's lifetime, `flush()`es per record,
  context-manager-protocol for clean shutdown.
- **`mypy soweak` runs clean.** The strict-mode config in
  `pyproject.toml` is now actually obeyed. Fixed 5 latent errors
  including a `PackageMetadata.get()` call that was wrong on every
  supported Python version and a missing return annotation on
  `SecurityError.signals`.
- **`Pipeline.arun` captures the original boundary** before enforcers
  mutate the payload, so audit emissions reflect where the rule ran,
  not where the (possibly transformed) payload ended up.
- **`@guarded_tool` rate limiter is no longer hard-coded in-process.**
  Accepts an optional `rate_limit_store=WindowStore`, matching the
  v3.7 storage infrastructure that other limiters already used.

### Changed

- **`Severity` is now an `IntEnum`.** Sorts, compares, and works with
  plain-int callers without `.value` reach-through. `.label` and
  `.weight` properties are unchanged.
- **`Pipeline.arun` uses `AuditLog.arecord`** instead of sync `record`,
  so blocking audit sinks don't stall the event loop.
- **`sanitize_html` and `is_safe_sql` are tiered**: stdlib-only
  baseline always, stronger `bleach` / `sqlparse` backends when
  `[output]` is installed. Same Python signature in both cases.
- **`pyproject.toml` mypy `[[overrides]]`** expanded to cover every
  optional third-party module the library lazy-imports.
- **`grounding` regex internals** — `_TOKEN_RE` is now Unicode-aware
  (`\w{3,}`), `split_sentences` handles CJK/Arabic/Urdu terminators.
- **Examples are tested via mocks in CI** rather than relying on a
  reviewer to manually run them against real APIs.

### Honest framing

- The earlier v3.0 — v3.10 series shipped over a compressed
  development period and reflects the initial public publication of
  soweak rather than ten months of incremental releases. v3.11 is the
  first release that has CI, has been mypy-audited end-to-end, and
  has had its production-gap list closed out.
- `THREAT_MODEL.md` now documents explicit out-of-scope items rather
  than leaving them implicit.

### Migration

See `MIGRATION.md`. No breaking changes for code that already used the
documented public API. Recommended: switch SQLite-store and
`JsonLinesAuditLog` callers to context-manager form (`with ... as`)
for clean shutdown.

---

## [3.0.0 – 3.10.0] — initial publication (2026-05-11)

soweak's initial public surface, shipped as ten minor versions to keep
each capability shift on a clean semver boundary. All ten versions were
cut on the same day; release order matches the architectural roadmap.

* **3.0.0** — rewrite as an LLM-security middleware framework. Replaces
  the v2 input-regex scanner with the boundary/policy/pipeline model.
  Ships LLM01 (prompt injection), LLM02 input DLP, LLM07 system-prompt
  leakage detectors and the LangChain / OpenAI / Gemini adapters.
* **3.1.0** — bidirectional LLM02 (output DLP) and the LLM05 output
  toolkit: HTML / SQL / shell pattern packs, `sanitize_html`,
  `URLAllowlist`, `is_safe_sql`, `html_sanitizer_enforcer`.
* **3.2.0** — LLM06 tool authorization (`@guarded_tool`, `authorize`,
  scopes / approval / rate limit), LLM10 budgets (`TokenBudget`,
  `CostBudget`, `BudgetEnforcer`, `RateLimitEnforcer`), streaming
  `RepetitionDetector`.
* **3.3.0** — LLM08 RAG defenses (`IndirectInjectionDetector`,
  `TenantIsolationDetector`, `ProvenanceDetector`,
  `RetrievalAnomalyDetector`) and LLM09 grounding heuristics
  (`CitationRequiredDetector`, lexical `GroundingDetector`).
* **3.4.0** — LLM03 supply-chain + LLM04 canary CLI: `soweak audit
  model / deps / canaries / policy`. Pure build-time tooling.
* **3.5.0** — observability and red-team CLI:
  `OpenTelemetryAuditLog`, `soweak.redteam` probe corpus + coverage
  report, `soweak redteam` CLI.
* **3.6.0** — async surface and `StreamingPipeline`. `Detector.ainspect`
  / `Enforcer.adecide` defaults; `Pipeline.arun` + `acheck_*` helpers.
* **3.7.0** — pluggable state persistence for budgets and rate limits.
  `CounterStore` / `WindowStore` interfaces + `InMemory*` + `Sqlite*`
  backends.
* **3.8.0** — optional ML classifier detector for LLM01.
  `MLClassifierDetector` (dep-free), `transformers_classifier`
  factory under `[ml]` extras.
* **3.9.0** — declarative YAML / JSON policy DSL. `load_policy`,
  `build_policy`, full detector/enforcer registry.
* **3.10.0** — more ML model integrations: toxicity classifier,
  LLM-as-judge adapter, embedding-based grounding
  (`EmbeddingGroundingDetector` + sentence-transformers factory under
  `[embeddings]`).

For per-version specifics see the git log for the corresponding tag.

---

## [2.x and earlier]

Pre-rewrite. soweak v2 was a single-file regex-on-input scanner with
ten "OWASP detectors" that scanned user prompts for problems whose
real defense lives at other boundaries. v3 was a clean break; v2.x is
unsupported and not on PyPI.
