# OWASP coverage

OWASP keeps three lists of the main risks of AI applications: for
[apps with a language model](https://genai.owasp.org/llm-top-10/), for
[agents](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/), and for
[MCP servers](https://owasp.org/www-project-mcp-top-10/) (still a beta). This page says what soweak has for
each risk, and what is left for you.

- **Stops**: a control refuses the call whatever the text says, as long as calls go through it.
- **Helps**: it stops one form of the attack, or recognises common cases and misses others.
- **Your job**: the protection has to come from somewhere else. soweak has a small part at most.

## Agents

| Risk | soweak | With | Still yours |
| --- | --- | --- | --- |
| ASI01 Agent Goal Hijack | helps | [data-flow rules](tools-and-agents.md#what-a-conversation-has-read), [document checks](retrieval-and-output.md) | record what the agent reads |
| ASI02 Tool Misuse and Exploitation | stops | [scopes, approvals](tools-and-agents.md), [argument rules](agent-limits.md) | a rule for every tool that changes something |
| ASI03 Identity and Privilege Abuse | helps | [scopes per user](tools-and-agents.md) | logins, and short-lived credentials for each agent |
| ASI04 Agentic Supply Chain Vulnerabilities | helps | [pinned MCP tools](mcp.md), [project scan](project-scan.md) | read tools before you pin them |
| ASI05 Unexpected Code Execution (RCE) | helps | [approvals](tools-and-agents.md), [argument rules](agent-limits.md), shell patterns | a sandbox for generated code |
| ASI06 Memory & Context Poisoning | helps | [`MemoryGuard`](memory-and-messages.md) | say truthfully where each text comes from |
| ASI07 Insecure Inter-Agent Communication | helps | [signed messages](memory-and-messages.md#messages-between-agents) | one key for each pair of agents |
| ASI08 Cascading Failures | helps | [step limits, kill switch](agent-limits.md), [budgets](budgets.md) | check results between agents |
| ASI09 Human-Agent Trust Exploitation | your job | approvals show the real arguments | show the action, not the agent's summary |
| ASI10 Rogue Agents | helps | [kill switch](agent-limits.md), [audit log](audit-log.md) | watch the log, decide who may stop what |

## MCP

| Risk | soweak | With | Still yours |
| --- | --- | --- | --- |
| MCP01 Token Mismanagement & Secret Exposure | helps | [removal of known key formats](getting-started.md), [project scan](project-scan.md) | a secret store, short-lived tokens |
| MCP02 Privilege Escalation via Scope Creep | helps | [scopes](tools-and-agents.md), [pinned tools](mcp.md) | review what you granted |
| MCP03 Tool Poisoning | helps | [`McpGuard`, pinned tools](mcp.md) | read the definitions before you pin them |
| MCP04 Software Supply Chain Attacks & Dependency Tampering | helps | [package check, project scan](project-scan.md) | pinned hashes, a vulnerability scanner |
| MCP05 Command Injection & Execution | helps | [`is_safe_sql`](retrieval-and-output.md#sql), [argument rules](agent-limits.md), shell patterns | never build a command from text |
| MCP06 Intent Flow Subversion | helps | [data-flow rules](tools-and-agents.md#what-a-conversation-has-read), [`McpGuard`](mcp.md) | approval for steps that can't be undone |
| MCP07 Insufficient Authentication & Authorization | your job | [scopes](tools-and-agents.md) on a server that you write | check the token of every request |
| MCP08 Lack of Audit and Telemetry | helps | [audit log](audit-log.md) | keep it where the agent can't write |
| MCP09 Shadow MCP Servers | your job | [project scan](project-scan.md) finds them in a repository | look for others in your network |
| MCP10 Context Injection & Over-Sharing | helps | [tenant check](retrieval-and-output.md), [`MemoryGuard`](memory-and-messages.md) | one session and memory for each user |

## Apps with a language model

Here **holds** and **finds** say for each control whether it depends on recognising an attack.
**Before you deploy** means a check in your build.

| Risk | 2025 | 2026 | What soweak has | Kind |
| --- | --- | --- | --- | --- |
| Prompt injection | LLM01 | LLM01 | [patterns](getting-started.md), [classifiers and judges](classifiers.md) | finds |
| | | | [tool and data-flow rules](tools-and-agents.md) to limit the damage | holds |
| Sensitive information disclosure | LLM02 | LLM02 | [detection and removal](getting-started.md) of secrets and personal data, in and out | finds |
| Excessive agency | LLM06 | LLM03 | [scopes, approvals, rate limits, data-flow rules](tools-and-agents.md) | holds |
| Supply chain | LLM03 | LLM04 | [pinned MCP tools](mcp.md) | holds |
| | | | [`soweak audit model`, `deps` and `mcp`](command-line.md), [`packages` and `project`](project-scan.md) | before you deploy |
| Data and model poisoning | LLM04 | LLM05 | [`soweak audit canaries`](command-line.md#check-models-and-installed-packages) | before you deploy; a hint, no proof |
| Unbounded consumption | LLM10 | LLM06 | [token and cost budgets, rate limits](budgets.md) | holds |
| | | | [loop detection](budgets.md#a-model-that-repeats-itself) | finds |
| Misinformation | LLM09 | LLM07 | [citation and grounding checks](retrieval-and-output.md#claims-without-a-source) | finds; no fact check |
| System prompt leakage (2026: hidden context exposure) | LLM07 | LLM08 | [canaries](retrieval-and-output.md#checks-on-a-reply) in the reply | holds for the marker itself |
| | | | extraction patterns in the input | finds |
| Vector and embedding weaknesses | LLM08 | LLM09 | [tenant isolation, provenance](retrieval-and-output.md) | holds, once set up as the guide says |
| | | | score outliers, hidden instructions | finds |
| Improper output handling | LLM05 | LLM10 | [link allowlists](links.md), [HTML cleaning, SQL checks](retrieval-and-output.md) | holds, within their limits |
| | | | HTML, SQL and shell patterns | finds |

## In code, and for a review

```python
from soweak.risks import RISKS

risk = RISKS["ASI06"]
risk.title, risk.coverage.value  # -> ('Memory & Context Poisoning', 'soweak helps')
```

`risk.how` and `risk.your_job` say more. To see how your own policy does, run
[`soweak test policy.yaml`](command-line.md#attack-your-own-setup). For a security review,
`soweak aisvs` prints a checklist by requirement of the OWASP
[AI Security Verification Standard](https://github.com/OWASP/AISVS) 1.01.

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
