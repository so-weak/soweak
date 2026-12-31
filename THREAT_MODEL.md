# soweak threat model

This document tells you what soweak is built to defend against, what it
explicitly is not, and which defenses are enforced and which are heuristics.
Read this before deploying soweak as a security control.

## Operating assumptions

soweak runs **as middleware inside your application process**. It assumes:

1. The application code (the policy definition, the call sites of
   `pipeline.check_input` etc.) is trusted. If the attacker can modify
   your Python, soweak provides no value.
2. The LLM provider returns what the model produced. The *model* is not
   trusted: its replies and tool calls are checked like any other input,
   because text it read may have taken it over.
3. The host environment is not under active root-level compromise.
4. Optional dependencies (bleach, sqlparse, sentence-transformers,
   transformers) are honest implementations of their advertised APIs.

If any of these is false, soweak's guarantees don't hold.

## Trust boundaries

```text
                                    ┌──────────────────────────────┐
                                    │     UNTRUSTED                │
   ┌─────────┐                      │                              │
   │  user   │ ──── prompt ───────▶ │  on_input boundary           │
   └─────────┘                      │   (pattern, ML, DLP)         │
                                    │                              │
                                    │  on_retrieval boundary       │
   ┌────────────┐                   │   (tenant, provenance,       │
   │ corpus /   │ ──── docs ──────▶ │    indirect injection)       │
   │ vector DB  │                   │                              │
   └────────────┘                   │                              │
                                    │  on_tool_call boundary       │
                                    │   (scopes, approval, rate)   │
                                    │                              │
                                    │  on_output boundary          │
   ┌────────────┐                   │   (DLP, sanitize, canary,    │
   │  the LLM   │ ──── tokens ────▶ │    toxicity, grounding)      │
   └────────────┘                   │                              │
                                    └──────────────────────────────┘
                                            │
                                            ▼
                                       TRUSTED app code
```

Anything entering the box from the left is **untrusted by default**.
Anything that has passed through a boundary's enforcer is **trusted only
for the decision the enforcer made**: a BLOCK is reliable, an ALLOW means
"no rule in this policy fired", not "verified safe".

## In scope — soweak addresses

Each defense is one of three kinds. The difference matters more than the list:

- **Enforced**: holds whatever the text says, as long as calls go through it. An
  attacker has to find a bug.
- **Heuristic**: recognises known patterns. It stops careless and common
  attacks. An attacker who can try repeatedly will find a wording that passes.
- **Build-time** or **advisory**: tells you about a problem before you deploy.

Categories are given as 2025 id / 2026 id. ASI is the OWASP Agentic Top 10, MCP the OWASP
MCP Top 10; [`docs/owasp-coverage.md`](docs/owasp-coverage.md) goes through those lists.

| OWASP | Defense | Kind |
| --- | --- | --- |
| LLM01 / LLM01 Prompt injection | `prompt_injection_detector`, `IndirectInjectionDetector`, classifiers, LLM judges | Heuristic |
| LLM02 / LLM02 Sensitive information | `input_dlp_detector`, `output_dlp_detector` with `RedactEnforcer` | Heuristic: known key and data formats |
| LLM05 / LLM10 Output handling | `sanitize_html`, `URLAllowlist`, `is_safe_sql` | Enforced, with the `[output]` extra; see the limitations below |
| | `link_guard_enforcer` | Enforced: targets off the allowlist are removed |
| | `output_html_detector`, `output_sql_detector`, `output_shell_detector` | Heuristic |
| LLM06 / LLM03 Excessive agency | `@guarded_tool`: scopes, approvals, rate limits | Enforced |
| | `FlowDetector`, `@flow_tool`: no sending once untrusted and private data meet | Enforced, for what you record in the session |
| | the same: arguments copied from untrusted text | Heuristic: finds copies, not paraphrases |
| | `ToolRuleDetector` (ASI02, MCP02): argument rules, calls per session | Enforced |
| | `KillSwitch` (ASI10): a stop by an operator | Enforced at the next check; a running tool ends first |
| | `SafeFetcher` (ASI05): internal addresses, redirects, DNS rebinding | Enforced for requests that it makes |
| | `MessageVerifier` (ASI07, ASI03, MCP07) | Enforced for sender, recipient, content, age and replay; what the message says is not checked |
| LLM07 / LLM08 System prompt leakage | `CanaryDetector` | Enforced for the marker itself; a paraphrased prompt passes |
| | extraction patterns in the input | Heuristic |
| LLM08 / LLM09 Vector and embedding | `TenantIsolationDetector` | Enforced, if the documents carry their tenant |
| | `ProvenanceDetector` | Enforced, with `BlockEnforcer(min_severity=Severity.MEDIUM)`: its signals are `MEDIUM` |
| | `RetrievalAnomalyDetector` | Heuristic, `MEDIUM` as well |
| LLM10 / LLM06 Unbounded consumption | `TokenBudget`, `CostBudget`, `RateLimiter` | Enforced |
| | `StepLimit` (ASI08) | Enforced, for runs that start with `StepLimit.enter` |
| | `RepetitionDetector` | Heuristic |
| LLM09 / LLM07 Misinformation | `CitationRequiredDetector`, `GroundingDetector`, `EmbeddingGroundingDetector` | Heuristic, and not a fact check |
| LLM03 / LLM04 Supply chain | `soweak audit model`, `soweak audit deps` | Build-time |
| | `McpGuard`, `pin_tools`: MCP tool definitions that changed | Enforced |
| | `scan_tools`: MCP tool definitions with instructions in them | Heuristic |
| | `soweak audit project` (ASI04, MCP09): MCP servers off your list, without a version, with secrets | Build-time |
| | the same: hostile text in `AGENTS.md`, rules and skills | Heuristic |
| | `soweak audit packages` (MCP04): look-alike and missing packages | Build-time; by name only |
| LLM04 / LLM05 Data and model poisoning | `MemoryGuard` (ASI06, MCP10) | Enforced for changes, owner, expiry and trust; an old entry put back only with `versions=`; the wording is a heuristic |
| | `soweak audit canaries` | Advisory |

## Out of scope — soweak does NOT defend against

### Categorically out of scope

* **Hallucinations that share vocabulary with the source.** The grounding
  heuristics check lexical or embedding overlap; a plausible paraphrase
  that mirrors the source's wording will pass. Use a fact-checking
  pipeline if you need real-claim verification.
* **Novel jailbreaks not yet in the pattern packs or the ML classifier's
  training data.** Pattern packs grow per release; we make no claim of
  exhaustiveness.
* **Steganographic / multi-modal attacks** outside the text channel
  (audio-prompt injection, image OCR injection). v3.x is text-only.
* **Side-channel attacks on the LLM provider.** Timing, token counts,
  cost variance, retry behaviour. Not in scope.
* **Membership inference / model extraction.** Out of scope; these are
  training-time properties.
* **Adversarial examples in the embedding space.** Crafted text whose
  embedding lies inside the retrieval cluster despite carrying a
  malicious payload. Out of scope.
* **Compromise of the underlying model.** A backdoored model that
  responds correctly to canary prompts and maliciously to a hidden trigger
  is undetectable from this layer.
* **Compromise of the host or of your application code.** soweak runs
  in-process; an attacker with code execution has already won.
* **Cross-tenant data leakage outside the retrieval boundary.** Soweak
  enforces tenant isolation only on documents flowing through
  `on_retrieval`. Tenant mixing inside your own database queries is your
  problem.

### Specific known limitations

* **In-process stores are in-process.** `InMemoryCounterStore` and
  `InMemoryWindowStore` reset on restart and do not share state across
  replicas. Use `SqliteCounterStore` / `SqliteWindowStore` for a single
  host, or implement the `CounterStore` / `WindowStore` ABCs against
  Redis/Postgres for multi-host.
* **`sanitize_html` output is safe between tags only**, not inside a
  `<script>`, a `<style>` or an attribute. `style` attributes are not inspected,
  so don't allow them. Install `[output]` to run `bleach` as a second check.
* **`is_safe_sql` accepts only `SELECT`, `INSERT`, `UPDATE` and `DELETE`**, and
  refuses what it doesn't recognise. It reads strings and comments the way
  several databases do, but it is not a full parser, and it doesn't judge what an
  allowed statement does: `DELETE FROM users` passes. Run generated SQL with a
  database role that has few rights.
* **Streams are guarded with a limited look-back.** Text is released only
  after it was scanned, except that the last `holdback_chars` (100) characters
  are all that is kept back. A match longer than that, whose end arrives after
  its beginning was released, is still blocked, but its first part was already
  shown.
* **`FlowSession` knows only what you record.** Text the model read without an
  `add_untrusted` or `add_private` call is invisible to it. A tool declared with
  `sends_out=False` that sends anyway is not stopped. An approval opens the gate
  for one call but never allows an argument copied from untrusted text.
* **The link guard trusts the hosts you list.** One that redirects, proxies or
  records requests still leaks. Text that isn't a link in Markdown is left alone,
  though some chat clients turn it into one: `evil.com/x`, `//evil.com`, e-mail
  addresses. Unusual harmless URLs may be removed. Renderers disagree about what
  is a link, so there can be forms we don't know. For a chat in a browser, also
  set a `Content-Security-Policy` with `img-src` and `style-src`: the browser then
  refuses to load what the guard missed.
* **A tool rule sees what a tool is asked**, not what it does with it. A file can
  become a link after its path was checked.
* **`SafeFetcher` can't tell that a public address is yours**, which is common with
  IPv6: list those networks. A URL can still carry data out in its path or host
  name; use `allowed_hosts`. `check_url` alone doesn't cover DNS rebinding or
  redirects.
* **Signed isn't true, and isn't secret.** `MemoryGuard` and `MessageVerifier`
  prove who wrote something. A misled agent signs what it was told to, and
  whoever holds the key can sign. Missing entries and messages aren't noticed.
* **MCP pinning covers definitions, not behaviour.** Without a lock, `McpGuard`
  trusts the first definition it sees of each tool. The scan misses rewording,
  other languages and encoded text. Prompts, resources, sampling requests, images
  and audio are not checked.
* **Adapters guard the calls they list, and nothing else.** Other generation
  APIs are refused. Anything you call through `client.unguarded`, or through
  the original client, is not checked.
* **Only text is scanned.** Images, audio and files in a request pass through
  unchecked.
* **`@guarded_tool(approval="human")` blocks the calling thread.** The
  default handler runs synchronously. For non-blocking approval flows,
  supply your own `approval_handler` that queues the request and returns
  False until approved out-of-band.
* **Patterns miss most injections.** On held-out public prompts the default
  rules caught 11 of 60 attacks (18%) and blocked 1 of 282 harmless prompts;
  `benchmarks/run.py` repeats the measurement. Role-play attacks mostly pass.
* **Patterns are English-focused.** The request to ignore the instructions is also
  recognised in German, Spanish, French, Portuguese, Italian, Russian and
  Chinese. Everything else is English only.
* **Some disguises are not undone:** leetspeak, spaced-out letters, ROT13, hex and
  encodings inside each other. Invisible characters, look-alike letters, HTML
  entities, base64 and percent-encoding are.
* **Text about attacks looks like an attack.** A prompt that quotes "ignore
  previous instructions" is blocked, and so are examples of credentials in
  documentation.
* **Grounding in Chinese and Japanese is coarse:** a whole sentence counts as one
  word.
* **The OWASP probe corpus in `soweak.redteam` is a smoke test, not an
  evaluation suite.** It checks that the default policy catches a small
  set of canonical probes; passing it does *not* certify the policy. **`soweak test`
  is a smoke test too:** its texts are few and public.

## Defense in depth

soweak is **one** layer of a complete LLM-security stack. It does not
replace:

* Provider-side moderation / safety endpoints.
* Application-level authz on tools and resources (soweak's scope
  framework is a *complement* to your real authz, not a replacement).
* HTTP-level rate limiting at the edge.
* Output-channel sanitization at the application's rendering / execution
  point (we recommend our `[output]` extras alongside, not instead of,
  framework-native sanitizers).
* Logging, monitoring, and incident response.

Treat any single soweak decision as advisory until you've layered other
controls behind it.

## Threat-model changes

Material changes to this document are listed in `CHANGELOG.md` under the
release that introduced them. The "Out of scope" list in particular is
expected to shrink over time as new defenses ship; see `ROADMAP.md` for
what's planned.
