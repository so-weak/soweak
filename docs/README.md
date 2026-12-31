# soweak guides

New here? Read [getting started](getting-started.md) first. It takes ten minutes.
After that, open only the guide for the thing you want to protect. Every guide
starts with the problem and an example that runs, then lists the options, then
says what the control doesn't do.

| Guide | It answers |
| --- | --- |
| [Getting started](getting-started.md) | How do I install it, write a first policy and read the result? |
| [LLM clients](llm-clients.md) | How do I guard OpenAI, Anthropic, Google or LangChain calls, and streams? |
| [Tools and agents](tools-and-agents.md) | How do I limit what an agent can do, even when it was tricked? |
| [Limits for agents](agent-limits.md) | How do I cap what a tool may be asked, end a run that loops, and stop an agent at once? |
| [Fetching URLs](fetching-urls.md) | How do I let a model open web pages without opening my network? |
| [Links and images](links.md) | How do I stop a reply from leaking data through a URL? |
| [MCP servers](mcp.md) | Can I trust the tools of an MCP server, and did they change? |
| [Project scan](project-scan.md) | Is a repository safe to open with a coding agent, and are its packages real? |
| [Memory and messages](memory-and-messages.md) | How do I keep an agent's memory, and messages between agents, from being forged? |
| [Budgets and rate limits](budgets.md) | How do I cap tokens, cost and requests for each user? |
| [Retrieval and output](retrieval-and-output.md) | How do I check documents, and HTML, SQL or claims in a reply? |
| [Classifiers and LLM judges](classifiers.md) | How do I use a trained model, or another LLM, as a detector? |
| [Policy files](policy-files.md) | How do I keep the rules in YAML or JSON? |
| [Audit log](audit-log.md) | How do I record every decision, without recording the secrets? |
| [Command line](command-line.md) | How do I scan text and check a policy, model or MCP server in CI? |
| [Detection results](detection-results.md) | How many attacks are caught, and how many harmless prompts blocked? |
| [OWASP coverage](owasp-coverage.md) | Which OWASP risks are covered, and by what? |
| [Extending](extending.md) | How do I write my own detector, enforcer or storage? |

Other documents:

- [Threat model](../THREAT_MODEL.md): which controls hold, which only find known
  patterns, and what is out of scope. Read it before you rely on soweak.
- [Migration guide](../MIGRATION.md) and [changelog](../CHANGELOG.md).
- [Examples](../examples): complete scripts for each client.
- [Security policy](../SECURITY.md): how to report a vulnerability.
