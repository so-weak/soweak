"""What soweak can do for each requirement of the OWASP AISVS 1.01.

The `AI Security Verification Standard <https://github.com/OWASP/AISVS>`_ is a list of
requirements to test an AI application against. :func:`aisvs_report` goes through it and
says where soweak has something, so that you know what is left for you::

    from soweak.aisvs import aisvs_report

    print(aisvs_report())  # Markdown; "json" for data
    print(aisvs_report(level=1))  # only what every application should meet

* ``provides``: the features do what the requirement asks, for everything that goes
  through them and once they are set up as described.
* ``helps``: they do a part of it. The text says which part, or what is missing.
* ``not covered``: soweak has nothing for it.

**This is not a certification**, and nobody at OWASP has reviewed it. It is about soweak,
not about your application: :func:`soweak.selftest.run_selftest` tries out your policy.

The report has the ids and levels of the standard, and our own words. Read the
requirement itself in the standard, which is licensed under CC BY-SA 4.0.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType

import soweak

#: The version of the standard that this module is about.
AISVS_VERSION = "1.01"
_SOURCE = "https://github.com/OWASP/AISVS"

#: What each chapter is about, in our words.
_CHAPTERS = {
    2: "Input",
    5: "Access and tenants",
    6: "Models from others",
    7: "Answers",
    8: "Memory and vector stores",
    9: "Agents and tools",
    10: "MCP",
    11: "Attacks on the model",
    12: "Logs and monitoring",
}
_LEFT_OUT = {
    "C1": "training data",
    "C3": "building and releasing models",
    "C4": "servers and hardware",
}
_COVERAGE = {"+": "provides", "~": "helps"}

#: id, level, + (provides) or ~ (helps), features | how. A feature is a name in soweak or
#: a full path. Read the whole requirement before you change a sign: a claim that isn't
#: true is worse than a gap.
_COVERED = """
2.1.1 1 ~ soweak.normalize.normalize | Detectors also read a cleaned copy, without disguises. The text that goes on to the model is the original.
2.1.2 1 ~ soweak.detectors.prompt_injection_detector | Known attacks are also found behind look-alike letters, invisible characters and Base64. Other disguises aren't undone.
2.1.3 1 + soweak.detectors.prompt_injection_detector IndirectInjectionDetector BlockEnforcer | Patterns for prompts and documents, and a block. Most new wordings get past them, and only text is read.
2.1.5 1 ~ soweak.detectors.PatternMatchDetector | A pattern of your own can refuse every character that you don't allow. Nothing is refused by default.
2.1.7 2 ~ soweak.detectors.prompt_injection_detector | Common markers of chat templates are reported and can be blocked. They aren't escaped.
2.2.1 1 ~ MLClassifierDetector | Compares the score of a classifier with your threshold. The classifier is yours to bring.
5.1.2 3 ~ MessageSigner MessageVerifier | Messages between your agents are signed, valid for minutes and for one recipient. They grant no rights, and other systems don't know them.
5.2.2 2 ~ TenantIsolationDetector | Refuses documents of another tenant after the search. Rights inside a tenant are yours to check.
5.2.4 2 ~ soweak.detectors.output_dlp_detector RedactEnforcer | Masks known formats of keys and personal data in answers, whoever asks.
6.1.3 2 + soweak.audit_tools.verify_against_manifest | `soweak audit model` compares a file with the SHA-256 that you recorded for it.
6.1.4 2 ~ soweak.audit_tools.run_canaries | `soweak audit canaries` runs your prompts and checks each answer for texts you expect or forbid. The prompts are yours.
7.1.2 1 ~ RepetitionDetector | Can end an answer that goes round in circles. It sets no limit on the length.
7.2.1 2 ~ GroundingDetector | Scores how much of each sentence is in the retrieved text. That is a hint, not a measured confidence.
7.2.2 2 ~ GroundingDetector BlockEnforcer | Blocks answers with sentences below the threshold of that score. What to show instead is up to you.
7.3.1 1 ~ MLClassifierDetector | Every answer can go through a classifier. The classifier is yours to bring.
7.3.2 2 ~ soweak.detectors.CanaryDetector soweak.detectors.output_dlp_detector | Blocks answers with your marker or a known format of a key. A paraphrase passes.
7.3.3 2 ~ link_guard_enforcer URLAllowlist | Takes out links and images to hosts that aren't on your list. Add a Content-Security-Policy for forms that the guard doesn't know.
7.3.4 3 ~ soweak.detectors.CanaryDetector | Finds your marker also when it is disguised. Keys, HTML and commands in an answer are only found undisguised.
7.4.1 1 ~ CitationRequiredDetector | Reports long answers without a citation. Whether the source fits isn't checked.
7.4.3 2 ~ GroundingDetector | Reports sentences that have little in common with the retrieved text.
8.1.2 2 ~ MemoryGuard | Refuses an entry whose source, owner or trust was changed after it was written. The store itself still takes the change.
8.1.3 2 ~ TenantIsolationDetector MemoryGuard | Refuses what belongs to another tenant, and entries of another user. This happens after the search.
8.2.1 1 ~ soweak.detectors.input_dlp_detector RedactEnforcer | Masks known formats, if you send a text through the pipeline before you embed it.
8.2.3 2 ~ MemoryGuard | Every entry has a source, and what a model wrote after it read untrusted text counts as untrusted. Keep the key away from tools.
8.3.1 2 ~ MemoryGuard | Entries that are older than their `ttl` aren't given back. That holds for entries written with it, not for your other vectors.
8.3.2 2 ~ MemoryGuard | `forget` makes one entry unreadable, if you use `versions=`. To forget everything, clear your store.
9.1.1 1 ~ guarded_tool ToolRule | Limits how often each tool is called. There is no limit on its time, memory or network use.
9.1.2 1 + TokenBudget CostBudget StepLimit | Limits on tokens, cost, steps and depth. Your application has to charge what it used.
9.1.3 2 + KillSwitch KillSwitchEnforcer | One command stops every agent that shares the store, at its next check. A tool that is running ends first.
9.2.1 1 + guarded_tool | With `approval="human"` a function doesn't start before your handler says yes. You choose the functions and ask the person.
9.2.2 2 ~ ToolCall FlowCall | The handler gets all arguments as the function will get them. How a person sees them is up to you.
9.2.6 2 ~ soweak.ml.llm_judge_classifier MLClassifierDetector | A second model can judge tool calls beside the fixed rules. The model is yours to bring.
9.3.5 2 ~ FlowDetector | Once a conversation has read untrusted and private data, tools that send data out are refused. Other tools stay open.
9.3.7 2 ~ URLAllowlist soweak.fetch.SafeFetcher McpGuard soweak.packages.check_packages | Lists of allowed hosts and MCP tools; packages are checked by name. Your agent has to ask them first.
9.4.1 2 ~ MessageSigner | Each agent signs with its own name and key. Only your other agents know these.
9.4.3 3 ~ MessageVerifier MemoryGuard | The old and the new key work side by side while you replace one. The schedule is yours.
9.4.4 3 + MemoryGuard | Stored entries are signed, and a changed one is refused. Use `versions=`, or an old entry can be put back.
9.5.1 2 + guarded_tool ToolRule ToolRuleDetector | Scopes decide which tools may run, and rules for arguments with which values.
9.5.3 2 + guarded_tool FlowDetector ToolRuleDetector | Scopes, approvals and rules are decided in code, never by the model. This holds for the tools that you guard.
9.5.4 2 ~ soweak.detectors.input_dlp_detector RedactEnforcer soweak.project.scan_project | Masks known formats in what the model reads, and reports secrets that MCP configs have in plain text.
9.5.5 2 ~ MessageVerifier | Accepts messages only from the senders that you list. What each of them may ask for is yours to check.
9.5.6 3 ~ guarded_tool | Compares the scopes at every call with those in the Context. Keeping the Context up to date is yours.
9.6.1 1 + KillSwitch KillSwitchEnforcer | Refuses new requests and answers, and ends a stream at its next piece. A request that is already running isn't cancelled at the provider.
9.6.2 2 ~ guarded_tool | Without a yes the function doesn't run. The time limit has to be in your handler.
9.6.3 3 ~ KillSwitch | Can be used from a shell, through a file. Keep that file where the agent can't write.
10.1.2 2 ~ soweak.project.scan_project McpGuard | Reports servers in a repository that aren't on your list. It doesn't keep a client from connecting to one.
10.2.5 2 ~ guarded_tool ToolRuleDetector | Checks scopes and arguments on a server that you write. You check the token and fill the Context.
10.3.1 1 ~ soweak.project.scan_project | Reports configs that reach a server over plain http.
10.4.2 1 + McpGuard | Screens definitions and results, if the pipeline has rules for retrieval. Known wordings are found, most new ones aren't.
10.4.3 1 ~ ToolRule ToolRuleDetector | On a server that you write, refuses arguments that aren't in the rule or are too long. Your framework may drop unknown ones before that.
10.4.6 2 ~ MessageSigner MessageVerifier | Can sign a result with an id and a time and accept it once, if you build it into both sides. McpGuard doesn't do it.
10.4.8 3 + McpGuard pin_tools | A tool whose definition differs from the lock is refused until you make a new lock.
11.1.2 1 ~ soweak.audit_tools.run_canaries | `soweak audit canaries` runs a file with your prompts and what each answer must have. The prompts are yours.
11.2.2 1 ~ RateLimitEnforcer | A limit for each user, tenant or session. Its size is yours, and so is a limit for all of them together.
11.4.1 2 ~ IndirectInjectionDetector RetrievalAnomalyDetector | Documents are checked for known orders and unusual search scores.
11.4.2 2 ~ BlockEnforcer ThresholdEnforcer | What a detector reports can be blocked, from the severity on that you choose. It only acts on what was found.
12.1.1 1 ~ JsonLinesAuditLog soweak.observability.OpenTelemetryAuditLog | Logs each decision with request, user, tenant and session. Prompts, answers, model and tokens aren't in it.
12.1.2 2 + JsonLinesAuditLog soweak.observability.OpenTelemetryAuditLog | Logs each decision with its reason, what was found and how severe it is.
12.2.1 1 ~ soweak.detectors.prompt_injection_detector JsonLinesAuditLog | Known patterns are detected and logged. The alert is yours.
12.2.3 2 ~ soweak.detectors.PatternMatchDetector soweak.detectors.system_prompt_extraction_detector | Patterns of your own, beside those for injection and for questions about the system prompt. Each text is judged alone.
12.2.5 2 ~ TokenBudget | Counts tokens by one field of the Context, such as the user or the session. Use one budget for each field.
12.3.2 2 ~ GroundingDetector | Reports sentences that the retrieved text doesn't support. This isn't a fact check.
12.4.2 2 ~ ToolCallEvent | Has the time, tool, arguments and decision of each guarded call. Who approved it isn't in there.
12.4.3 2 + KillSwitch | Stops and releases are logged with the name of who gave them, and refused calls with the reason.
12.5.4 2 ~ MemoryGuard ProvenanceDetector | Entries of a memory get a source, an owner and a time. Documents without a source are reported, not tagged.
"""

#: The others, as id:level.
_NOT_COVERED = """
2.1.4:1 2.1.6:2 2.1.8:3 2.2.2:1 2.2.3:2 2.2.4:3 5.1.1:3 5.2.1:2 5.2.3:2 5.2.5:2 5.2.6:3 5.2.7:3
5.3.1:2 5.3.2:3 6.1.1:1 6.1.2:1 6.2.1:1 6.2.2:2 6.2.3:2 7.1.1:1 7.1.3:2 7.2.3:3 7.4.2:1 7.4.4:3
8.1.1:1 8.2.2:2 8.2.4:3 8.2.5:3 8.3.3:3 9.2.3:2 9.2.4:2 9.2.5:2 9.2.7:2 9.2.8:3 9.2.9:3 9.2.10:3
9.2.11:3 9.3.1:1 9.3.2:1 9.3.3:2 9.3.4:2 9.3.6:2 9.3.8:3 9.3.9:2 9.4.2:2 9.5.2:2 9.5.7:2 10.1.1:1
10.1.3:2 10.2.1:1 10.2.2:1 10.2.3:1 10.2.4:2 10.2.7:1 10.2.8:1 10.2.9:2 10.2.10:2 10.3.2:1
10.3.3:1 10.3.4:2 10.3.5:3 10.3.6:2 10.4.1:1 10.4.4:2 10.4.5:2 10.4.7:2 10.4.9:2 10.4.10:2
10.4.11:1 10.4.12:2 10.4.13:2 10.4.14:1 10.4.15:2 10.4.16:2 10.4.17:2 10.4.18:2 10.4.19:1
10.4.20:2 10.4.21:2 11.1.1:1 11.1.3:1 11.1.4:2 11.1.5:3 11.1.6:2 11.2.1:1 11.2.3:2 11.2.4:2
11.2.5:3 11.3.1:1 11.3.2:2 11.3.3:3 11.3.4:3 11.3.5:2 11.4.3:3 12.1.3:2 12.1.4:2 12.2.2:2 12.2.4:2
12.2.6:3 12.3.1:1 12.3.3:2 12.3.4:3 12.4.1:2 12.5.1:1 12.5.2:1 12.5.3:2
"""


@dataclass(frozen=True)
class Requirement:
    """What soweak has for one requirement. ``how`` is empty if that is nothing."""

    id: str
    chapter: int
    level: int
    coverage: str = "not covered"
    features: tuple[str, ...] = ()
    how: str = ""


def _read() -> dict[str, Requirement]:
    found = []
    for line in _COVERED.strip().splitlines():
        head, how = line.split(" | ")
        id, level, sign, *features = head.split()
        chapter = int(id.split(".")[0])
        found.append(Requirement(id, chapter, int(level), _COVERAGE[sign], (*features,), how))
    for id, _, level in (item.partition(":") for item in _NOT_COVERED.split()):
        found.append(Requirement(id, int(id.split(".")[0]), int(level)))
    found.sort(key=lambda r: [int(part) for part in r.id.split(".")])
    return {r.id: r for r in found}


#: The requirements in the chapters for whoever builds an application, by id.
REQUIREMENTS: Mapping[str, Requirement] = MappingProxyType(_read())


def aisvs_report(format: str = "markdown", *, level: int = 3) -> str:
    """The checklist, as ``"markdown"`` or ``"json"``.

    ``level``: 1 for the requirements that every application should meet, 2 or 3
    for more. Each level includes those below it.
    """
    if format not in ("markdown", "json"):
        raise ValueError(f"format must be 'markdown' or 'json', got {format!r}")
    if type(level) is not int or level not in (1, 2, 3):
        raise ValueError(f"level must be 1, 2 or 3, got {level!r}")
    chosen = [r for r in REQUIREMENTS.values() if r.level <= level]
    count = Counter(r.coverage for r in chosen)
    summary = {name: count[name] for name in (*_COVERAGE.values(), "not covered")}
    note = (
        "This is not a certification, and OWASP has not reviewed it. It says what soweak can do "
        "if you use the features named, not what your application does."
    )
    if format == "json":
        report = {
            "standard": "OWASP AISVS",
            "version": AISVS_VERSION,
            "source": _SOURCE,
            "soweak": soweak.__version__,
            "note": note,
            "level": level,
            "summary": summary,
            "left_out": _LEFT_OUT,
            "requirements": [asdict(r) for r in chosen],
        }
        return json.dumps(report, indent=2)

    lines = [
        f"# soweak and AISVS {AISVS_VERSION}",
        "",
        f"What soweak {soweak.__version__} has for the requirements of the [OWASP AI Security "
        f"Verification Standard]({_SOURCE}) {AISVS_VERSION}, "
        + (f"levels 1 to {level}." if level > 1 else "level 1."),
        "",
        f"**{note}**",
        "",
        f"- **provides** ({summary['provides']}): the features do what the requirement asks, for "
        "everything that goes through them.",
        f"- **helps** ({summary['helps']}): they do a part of it.",
        f"- **not covered** ({summary['not covered']}): soweak has nothing for it.",
        "",
        "Left out, because they are for those who train or host models: "
        + ", ".join(f"{chapter} ({about})" for chapter, about in _LEFT_OUT.items())
        + ".",
    ]
    for chapter, about in _CHAPTERS.items():
        own = [r for r in chosen if r.chapter == chapter]
        lines += ["", f"## C{chapter} {about}", ""]
        if covered := [r for r in own if r.features]:
            lines += ["| Id | Level | soweak | With | How |", "| --- | --- | --- | --- | --- |"]
        for r in covered:
            features = ", ".join(f"`{name}`" for name in r.features)
            lines.append(f"| {r.id} | {r.level} | {r.coverage} | {features} | {r.how} |")
        if rest := [f"{r.id} (level {r.level})" for r in own if not r.features]:
            lines += [""] * bool(covered) + [f"Not covered: {', '.join(rest)}."]
    lines += [
        "",
        "Ids and levels are those of the standard, by The AISVS Project, CC BY-SA 4.0. The words "
        "are ours: read the requirement itself there.",
    ]
    return "\n".join(lines)


__all__ = ["AISVS_VERSION", "REQUIREMENTS", "Requirement", "aisvs_report"]
