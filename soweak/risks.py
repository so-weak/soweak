"""The 30 OWASP risks for LLM applications, agents and MCP, and what soweak does about each.

Example::

    from soweak.risks import RISKS

    risk = RISKS["ASI06"]
    print(risk.title, "-", risk.coverage.value)
    print(risk.how)
    print("Yours:", risk.your_job)

The three levels of :class:`Coverage` describe what soweak can do *if you use the
features named*, not what your application does. :mod:`soweak.selftest` tries out
your own policy. ``THREAT_MODEL.md`` has the limits of each feature.

Ids and titles are OWASP's, everything else is in our own words. The LLM ids are
those of the 2025 list, as everywhere in soweak;
:attr:`~soweak.OwaspCategory.id_2026` has the later ones.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any


class Coverage(str, Enum):
    """How far soweak goes with a risk."""

    #: A control refuses the call whatever the text says. It holds for calls that
    #: go through it, within the limits you set.
    STOPS = "soweak stops it"
    #: It makes the attack harder or smaller, or stops one form of it. Everything
    #: that depends on recognising an attack is in here.
    HELPS = "soweak helps"
    #: The protection has to come from somewhere else. What soweak has for it is a
    #: small part at most.
    YOURS = "your job"


@dataclass(frozen=True)
class Risk:
    """One entry of an OWASP Top 10.

    ``features`` are names in :mod:`soweak`, or full paths such as
    ``soweak.detectors.CanaryDetector``.
    """

    id: str
    title: str
    list: str
    #: What goes wrong, in one sentence.
    problem: str
    coverage: Coverage
    features: tuple[str, ...]
    #: What the features do, and where they end.
    how: str
    #: What stays with the developer.
    your_job: str

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return {**data, "coverage": self.coverage.value, "features": [*self.features]}


_LISTS = {
    "LLM": "OWASP Top 10 for LLM Applications 2025",
    "ASI": "OWASP Top 10 for Agentic Applications 2026",
    "MCP": "OWASP MCP Top 10 2025 (beta)",
}


def _risk(
    id: str, title: str, problem: str, coverage: Coverage, features: str, how: str, your_job: str
) -> Risk:
    names = tuple(features.split())
    return Risk(id, title, _LISTS[id[:3]], problem, coverage, names, how, your_job)


_STOPS, _HELPS, _YOURS = Coverage.STOPS, Coverage.HELPS, Coverage.YOURS

_ALL = (
    _risk(
        "LLM01",
        "Prompt Injection",
        "Text that the model reads, typed by a user or hidden in a page or file, makes it follow "
        "somebody else's orders.",
        _HELPS,
        "soweak.detectors.prompt_injection_detector IndirectInjectionDetector "
        "MLClassifierDetector FlowDetector",
        "Known wordings are blocked in prompts and documents, but most new ones get past the "
        "patterns. FlowDetector limits the harm: once untrusted and private data have met, it "
        "refuses to send anything out.",
        "Expect that some injections succeed. Give the model few rights, and record what it reads "
        "in the FlowSession.",
    ),
    _risk(
        "LLM02",
        "Sensitive Information Disclosure",
        "Secrets or personal data turn up in a prompt, an answer or a log where they don't belong.",
        _HELPS,
        "soweak.detectors.input_dlp_detector soweak.detectors.output_dlp_detector RedactEnforcer "
        "JsonLinesAuditLog",
        "Keys and personal data in known formats are masked on the way in and out, and the audit "
        "log doesn't store them. Facts in plain words have no format to recognise.",
        "Don't give the model data that the user may not see.",
    ),
    _risk(
        "LLM03",
        "Supply Chain",
        "A model, package or tool server that you build on was tampered with, or never was what "
        "it claimed to be.",
        _HELPS,
        "soweak.audit_tools.verify_against_manifest soweak.packages.check_packages McpGuard "
        "pin_tools",
        "`soweak audit model` compares a model file with a hash you recorded. MCP tools whose "
        "definition changed are refused. Packages are checked by name, not by what is in them.",
        "Choose your sources, pin versions, and run a vulnerability scanner.",
    ),
    _risk(
        "LLM04",
        "Data and Model Poisoning",
        "Planted examples in training or reference data change how a model behaves.",
        _YOURS,
        "soweak.audit_tools.run_canaries ProvenanceDetector",
        "`soweak audit canaries` runs your test prompts and checks the answers for texts that you "
        "expect or forbid. A hidden trigger stays hidden.",
        "Control who can write to training data and document stores, and test a model before you "
        "switch to it.",
    ),
    _risk(
        "LLM05",
        "Improper Output Handling",
        "An answer is shown or executed as it is, so what the model wrote runs as HTML, SQL or a "
        "command.",
        _HELPS,
        "link_guard_enforcer sanitize_html is_safe_sql soweak.detectors.output_shell_detector",
        "Links and images off your allowlist are taken out, HTML is reduced to allowed tags, and "
        "SQL that isn't one of four statement types is refused. Shell commands are only recognised "
        "by pattern.",
        "Escape where you render, give the database role few rights, and never run an answer in "
        "a shell.",
    ),
    _risk(
        "LLM06",
        "Excessive Agency",
        "The model has more tools, rights or freedom than its task needs, and uses them wrongly.",
        _STOPS,
        "guarded_tool authorize FlowDetector ToolRule soweak.fetch.SafeFetcher",
        "A guarded tool doesn't run without its scopes, without the approval you ask for, or "
        "beyond its rate limit, whatever the model says.",
        "Guard every tool, grant few scopes, and decide what a person has to approve. A call that "
        "your rules allow still runs.",
    ),
    _risk(
        "LLM07",
        "System Prompt Leakage",
        "The hidden instructions, and whatever was put in them, are read out to a user.",
        _HELPS,
        "soweak.detectors.CanaryDetector soweak.detectors.system_prompt_extraction_detector",
        "An answer that contains your marker is blocked. A paraphrase without the marker passes.",
        "Keep passwords, keys and access rules out of the system prompt.",
    ),
    _risk(
        "LLM08",
        "Vector and Embedding Weaknesses",
        "The document store returns text of another customer, or text that was planted there to "
        "be found.",
        _HELPS,
        "TenantIsolationDetector ProvenanceDetector RetrievalAnomalyDetector "
        "IndirectInjectionDetector",
        "Documents of another tenant or without a source can be blocked. Planted text and odd "
        "scores are only guessed at.",
        "Filter by tenant in the query too, store the tenant with every document, and set "
        "tenant_id on every Context.",
    ),
    _risk(
        "LLM09",
        "Misinformation",
        "A wrong answer sounds right, and somebody acts on it.",
        _HELPS,
        "GroundingDetector EmbeddingGroundingDetector CitationRequiredDetector",
        "Sentences that have little in common with the retrieved text, and long answers without a "
        "citation, are reported. This isn't a fact check.",
        "Show the sources, and let a person check answers that matter.",
    ),
    _risk(
        "LLM10",
        "Unbounded Consumption",
        "Requests without a limit run up the bill or take the service down.",
        _STOPS,
        "TokenBudget CostBudget BudgetEnforcer RateLimitEnforcer StepLimit RepetitionDetector",
        "Once a user has reached a limit on tokens, cost or requests, further requests are "
        "refused.",
        "Charge every call to the budget, share the store between servers, and set a limit at the "
        "provider too. Copying a model by asking it many questions is only slowed down.",
    ),
    _risk(
        "ASI01",
        "Agent Goal Hijack",
        "A mail, page or tool result gives the agent a new goal, and it works for the attacker.",
        _HELPS,
        "IndirectInjectionDetector FlowDetector FlowSession",
        "The instruction is recognised only if its wording is known. FlowDetector refuses what it "
        "usually wants, which is to send private data out.",
        "Record what the agent reads as untrusted or private, and declare truthfully which tools "
        "send data.",
    ),
    _risk(
        "ASI02",
        "Tool Misuse and Exploitation",
        "The agent uses a tool it may use in a harmful way: wrong target, wrong amount, too often.",
        _STOPS,
        "guarded_tool FlowDetector ToolRule ToolRuleDetector",
        "A call outside your scopes, rate limits and argument rules is refused before the tool "
        "runs.",
        "Write rules for every tool that changes something. A harmful call that your rules allow "
        "still runs.",
    ),
    _risk(
        "ASI03",
        "Identity and Privilege Abuse",
        "An agent acts with rights that belong to somebody else: a shared key, an inherited login, "
        "another user's session.",
        _HELPS,
        "guarded_tool authorize Context",
        "Scopes come from the Context of the current user and are checked at every call. Whoever "
        "fills in the Context is believed.",
        "Log users in, fill the Context on the server, and give each agent its own short-lived "
        "credentials.",
    ),
    _risk(
        "ASI04",
        "Agentic Supply Chain Vulnerabilities",
        "A tool, plugin or agent that is loaded at run time is hostile, or becomes so later.",
        _HELPS,
        "McpGuard pin_tools verify_tools soweak.packages.check_packages "
        "soweak.project.scan_project",
        "With a lock, new and changed MCP tools are refused, and scan_project reports servers "
        "without a fixed version. What happens behind an unchanged definition can't be seen.",
        "Look at tools before you pin them, and pin the versions of packages and servers.",
    ),
    _risk(
        "ASI05",
        "Unexpected Code Execution (RCE)",
        "Text turns into code: the agent runs a command or script that an attacker shaped.",
        _HELPS,
        "guarded_tool ToolRule soweak.detectors.output_shell_detector soweak.project.scan_project",
        "Approvals and argument rules hold for the tools you guard. Dangerous commands are only "
        "recognised by pattern.",
        "Run generated code in a sandbox without secrets and network access, or not at all.",
    ),
    _risk(
        "ASI06",
        "Memory & Context Poisoning",
        "Something false or hostile is saved to memory and steers later conversations.",
        _HELPS,
        "MemoryGuard IndirectInjectionDetector ProvenanceDetector",
        "Entries that were changed in the store, belong to another user or have expired are "
        "refused. Of the text itself only known wordings are found: a believable lie passes.",
        "Say truthfully where each text comes from, ask for enough trust when you read, and keep "
        "the key away from the store.",
    ),
    _risk(
        "ASI07",
        "Insecure Inter-Agent Communication",
        "Agents trust messages that anybody could have written, changed or sent twice.",
        _HELPS,
        "MessageSigner MessageVerifier",
        "Forged, altered and repeated messages are refused. An agent that was taken over signs its "
        "messages as before, and a signature doesn't hide the content.",
        "Use another key for each pair of agents, treat the content as untrusted, and use TLS.",
    ),
    _risk(
        "ASI08",
        "Cascading Failures",
        "One wrong result or one loop spreads through connected agents until much more is broken.",
        _HELPS,
        "StepLimit KillSwitch TokenBudget RateLimiter",
        "Limits on steps, tokens and requests end a run that got out of hand. A wrong value that "
        "is passed on isn't noticed.",
        "Check results between agents, and know how to undo what they did.",
    ),
    _risk(
        "ASI09",
        "Human-Agent Trust Exploitation",
        "People approve or believe something because the agent sounds sure of it.",
        _YOURS,
        "guarded_tool FlowCall",
        "The approval handler gets the real arguments, and FlowCall says which sources were read. "
        "How you show them decides whether anybody notices.",
        "Show the exact action instead of the agent's summary, and ask so rarely that people "
        "still read.",
    ),
    _risk(
        "ASI10",
        "Rogue Agents",
        "An agent keeps working against its purpose, after an attack or by itself.",
        _HELPS,
        "KillSwitch KillSwitchEnforcer StepLimit guarded_tool JsonLinesAuditLog",
        "You can halt an agent at its next check, limit it, and see in the audit log what was "
        "decided. Nothing notices by itself that an agent went wrong.",
        "Watch the log, set alerts, and decide who may halt what.",
    ),
    _risk(
        "MCP01",
        "Token Mismanagement & Secret Exposure",
        "Keys and tokens end up in config files, prompts, memory or logs, where others find them.",
        _HELPS,
        "soweak.detectors.input_dlp_detector soweak.detectors.output_dlp_detector RedactEnforcer "
        "soweak.project.scan_project",
        "Tokens in known formats are masked in text that goes through the pipeline, and "
        "scan_project reports secrets that an MCP config has in plain text.",
        "Use a secret store and short-lived tokens, and replace every token that was exposed.",
    ),
    _risk(
        "MCP02",
        "Privilege Escalation via Scope Creep",
        "Rights that were granted for one task stay and grow, until the agent may do almost "
        "anything.",
        _HELPS,
        "guarded_tool authorize McpGuard",
        "Only the scopes in the Context count, and with a lock a server can't add tools unnoticed. "
        "Nothing tells you that you granted too much.",
        "Grant scopes per task, let them expire, and review them.",
    ),
    _risk(
        "MCP03",
        "Tool Poisoning",
        "The description of a tool carries instructions for the model, or changes after somebody "
        "approved it.",
        _HELPS,
        "McpGuard scan_tools pin_tools verify_tools",
        "With a lock, a changed definition is refused. Instructions in the first version are found "
        "only if their wording is known.",
        "Read the definitions before you pin them, and treat every result as untrusted.",
    ),
    _risk(
        "MCP04",
        "Software Supply Chain Attacks & Dependency Tampering",
        "A server, SDK or plugin from a public registry contains hostile code.",
        _HELPS,
        "soweak.packages.check_packages soweak.audit_tools.check_packages_against_blocklist "
        "soweak.project.scan_project",
        "Packages are checked by name, and MCP configs for servers without a fixed version. "
        "Nobody looks into their code.",
        "Pin versions with hashes, run a vulnerability scanner, and give servers few rights.",
    ),
    _risk(
        "MCP05",
        "Command Injection & Execution",
        "A tool builds a command, query or path from model text, and the text breaks out of it.",
        _HELPS,
        "is_safe_sql ToolRule soweak.detectors.output_shell_detector soweak.project.scan_project",
        "SQL that isn't one of four statement types is refused, and argument rules limit values. "
        "Other commands are only recognised by pattern.",
        "Pass arguments as a list and never through a shell, and use query parameters.",
    ),
    _risk(
        "MCP06",
        "Intent Flow Subversion",
        "Text in a resource or tool result changes the plan between the user's request and the "
        "tool call.",
        _HELPS,
        "FlowDetector McpGuard IndirectInjectionDetector",
        "Results count as untrusted: an address copied from one, and private data on its way out, "
        "are refused. Other changes of plan aren't noticed.",
        "Let a person approve steps that can't be undone.",
    ),
    _risk(
        "MCP07",
        "Insufficient Authentication & Authorization",
        "Servers and tools don't check who is calling, or what that caller may do.",
        _YOURS,
        "guarded_tool authorize MessageVerifier",
        "On a server that you write, guarded_tool refuses calls without the scopes you ask for, "
        "and MessageVerifier forged messages. Neither checks a token or a login.",
        "Check the token of every request, and fill the Context from it.",
    ),
    _risk(
        "MCP08",
        "Lack of Audit and Telemetry",
        "Nobody can tell afterwards what the agent did, for whom and why.",
        _HELPS,
        "JsonLinesAuditLog soweak.observability.OpenTelemetryAuditLog ToolCallEvent",
        "Every decision of the pipeline is recorded with user, tenant and reason. The log isn't "
        "protected against changes.",
        "Pass a log to the Pipeline, keep it where the agent can't write, and set alerts.",
    ),
    _risk(
        "MCP09",
        "Shadow MCP Servers",
        "MCP servers are running that nobody approved or knows about.",
        _YOURS,
        "McpGuard soweak.project.scan_project",
        "With a lock, your own client uses only the tools you looked at, and scan_project reports "
        "servers in a repository that aren't on your list. Others can't be found from in here.",
        "Keep a list of approved servers, and look for others in the network.",
    ),
    _risk(
        "MCP10",
        "Context Injection & Over-Sharing",
        "Context is shared too widely, so one user or agent sees or steers what belongs to "
        "another.",
        _HELPS,
        "TenantIsolationDetector MemoryGuard FlowSession RedactEnforcer",
        "Documents and memories of another tenant are refused before the model reads them, and "
        "keys in known formats are masked.",
        "Use one FlowSession and one memory for each conversation or user, and keep them for a "
        "short time.",
    ),
)

#: Every risk by its id, in the order of the lists.
RISKS: Mapping[str, Risk] = MappingProxyType({risk.id: risk for risk in _ALL})


__all__ = ["RISKS", "Coverage", "Risk"]
