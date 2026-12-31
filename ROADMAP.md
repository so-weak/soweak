# soweak roadmap

What soweak is for, what comes next, and what it will not do. For past releases
see [`CHANGELOG.md`](CHANGELOG.md); for what is covered today see
[`THREAT_MODEL.md`](THREAT_MODEL.md).

## Principles

1. **Defend at the right boundary.** Only prompt injection can be looked for in
   the user's prompt. The other OWASP risks need a check on retrieval, tool
   calls, output or the build.
2. **Prefer controls that don't have to recognise an attack.** Published work
   shows that adaptive attackers get past every filter tested, classifiers
   included ([arXiv 2510.09023](https://arxiv.org/abs/2510.09023)). Scopes,
   approvals, data-flow rules, allowlists and budgets hold regardless of how
   the attack is worded. Detection is there to reduce noise.
3. **Fail loudly.** A check that can't be applied blocks or raises. It never
   lets data through silently.
4. **Say how well it works.** Detection numbers come from public datasets that
   anyone can rerun, and the poor ones are published too.
5. **No required dependencies.** The core stays plain Python.

## Next

- Injection patterns in more languages. Contributions are welcome, provided
  they come with benign examples as well as attacks.
- Redis-backed `CounterStore` and `WindowStore` as an extra.
- Guarded `messages.stream()` for Anthropic, and Google Live sessions.
- Adapters for more agent frameworks, chosen by demand: open an issue.
- AgentDojo results with a real model. The runner is in `benchmarks/`; the published
  numbers are for an agent that obeys every hidden instruction.
- Sigstore verification for model files in `soweak audit model`.

## Not planned

- **Checking facts.** The grounding detectors compare text; they can't tell
  whether it is true.
- **Scanning images, audio or files.** Convert them to text first and check that.
- **A hosted service.** soweak runs in your process, and your data stays there.
- **A default policy that claims to make an application "secure".** Which tools,
  tenants and data matter is something only you know.
