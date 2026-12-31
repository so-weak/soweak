# OWASP coverage

The [OWASP Top 10 for LLM applications](https://genai.owasp.org/llm-top-10/) lists the main risks of
an app that uses a language model. This page says what soweak has for each, and how far it goes.

**Holds** means that the control works whatever the text says, as long as calls go through it.
**Finds** means that it recognises common cases and misses others. **Before you deploy** means a
check in your build.

| Risk | 2025 | 2026 | What soweak has | Kind |
| --- | --- | --- | --- | --- |
| Prompt injection | LLM01 | LLM01 | [patterns](getting-started.md), [classifiers and judges](classifiers.md) | finds |
| | | | [tool and data-flow rules](tools-and-agents.md) to limit the damage | holds |
| Sensitive information disclosure | LLM02 | LLM02 | [detection and removal](getting-started.md) of secrets and personal data, in and out | finds |
| Excessive agency | LLM06 | LLM03 | [scopes, approvals, rate limits, data-flow rules](tools-and-agents.md) | holds |
| Supply chain | LLM03 | LLM04 | [pinned MCP tools](mcp.md) | holds |
| | | | [`soweak audit model`, `deps` and `mcp`](command-line.md) | before you deploy |
| Data and model poisoning | LLM04 | LLM05 | [`soweak audit canaries`](command-line.md#check-models-and-packages) | before you deploy; a hint, no proof |
| Unbounded consumption | LLM10 | LLM06 | [token and cost budgets, rate limits](budgets.md) | holds |
| | | | [loop detection](budgets.md#a-model-that-repeats-itself) | finds |
| Misinformation | LLM09 | LLM07 | [citation and grounding checks](retrieval-and-output.md#claims-without-a-source) | finds; no fact check |
| System prompt leakage (2026: hidden context exposure) | LLM07 | LLM08 | [canaries](retrieval-and-output.md#checks-on-a-reply) in the reply | holds for the marker itself |
| | | | extraction patterns in the input | finds |
| Vector and embedding weaknesses | LLM08 | LLM09 | [tenant isolation, provenance](retrieval-and-output.md) | holds, once set up as the guide says |
| | | | score outliers, hidden instructions | finds |
| Improper output handling | LLM05 | LLM10 | [link allowlists](links.md), [HTML cleaning, SQL checks](retrieval-and-output.md) | holds, within their limits |
| | | | HTML, SQL and shell patterns | finds |

## Two sets of numbers

OWASP renumbered its list in 2026. Signals, policies and logs keep the 2025 ids, so that existing
ones stay valid. `id_2026` gives the new one:

```python
from soweak import OwaspCategory

OwaspCategory.LLM06_EXCESSIVE_AGENCY.value  # -> 'LLM06'
OwaspCategory.LLM06_EXCESSIVE_AGENCY.id_2026  # -> 'LLM03:2026'
```

## Limits

Coverage isn't safety. A row in this table means that there is a tool for the risk, not that the risk
is gone once you install soweak: you choose the rules, the scopes and the hosts. The
[threat model](../THREAT_MODEL.md) lists what each control doesn't stop, and what is out of scope.
