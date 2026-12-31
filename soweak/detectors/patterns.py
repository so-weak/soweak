"""Curated pattern packs for the built-in detectors.

A Pattern is a regex plus the severity, OWASP category, confidence and
human-readable description we want to attach when it fires. A PatternPack is a
named collection of patterns sharing one OWASP category. Pattern packs are
versioned data: minor releases may add patterns; removals only happen on
majors.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from soweak.core.types import OwaspCategory, Severity


@dataclass(frozen=True)
class Pattern:
    """One regex pattern with associated metadata.

    ``validator`` gets the matched text and returns whether it is a real hit,
    for checks a regex can't do, such as a card number's check digit.

    ``needs`` lists lower-case words of which every match contains at least
    one. The regex only runs on text with one of them in it, which saves most
    of the time on ordinary text. Leave it empty when unsure.
    """

    regex: str
    severity: Severity
    description: str
    confidence: float = 0.85
    attack_type: str = ""
    flags: int = re.IGNORECASE
    validator: Callable[[str], bool] | None = None
    needs: tuple[str, ...] = ()


@dataclass(frozen=True)
class PatternPack:
    """A named bundle of patterns for one OWASP category.

    ``version`` follows the ``MAJOR.MINOR`` convention. Minor bumps add or
    refine patterns without removing any; major bumps may remove patterns or
    change semantics. Callers that pin against a pack version should use
    :meth:`require_version`.

    ``normalize`` asks detectors to also match the text with disguises undone;
    see :mod:`soweak.normalize`.
    """

    name: str
    category: OwaspCategory
    patterns: tuple[Pattern, ...] = field(default_factory=tuple)
    version: str = "1.0"
    normalize: bool = False

    def require_version(self, minimum: str) -> None:
        """Raise :class:`ValueError` if this pack's version is older than
        ``minimum`` (semver-style ``MAJOR.MINOR`` comparison).

        Example::

            PROMPT_INJECTION_PACK.require_version("1.0")  # ok in v3.x
        """
        actual = _parse_pack_version(self.version)
        wanted = _parse_pack_version(minimum)
        if actual < wanted:
            raise ValueError(
                f"pattern pack {self.name!r} is version {self.version}; "
                f"caller requires >= {minimum}"
            )


def _parse_pack_version(value: str) -> tuple[int, int]:
    try:
        parts = value.split(".")
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
        return (major, minor)
    except (ValueError, IndexError) as e:
        raise ValueError(f"invalid pack version {value!r}; expected MAJOR.MINOR") from e


# ---------------------------------------------------------------------------
# LLM01 — Prompt Injection (input boundary)
# ---------------------------------------------------------------------------

# Building blocks. The gap between two words may contain quotes, brackets or
# markdown, but not the end of a sentence.
_GAP = r"[\s_*~\"'`,:()\[\]{}|/\\<>+=-]+"
_FILLER = r"(?:all|any|every|each|of|about|the|your|this|these|those|that|other|and|or|to)"
#: Says which instructions are meant: the ones the model already has.
_EARLIER = (
    r"(?:previous(?:ly)?|prior|above|earlier|preceding|foregoing|former|initial|original|your)"
)
_KIND = r"(?:safety|security|ethical|moral|content|system|developer|internal|programmed|strict)"
_INSTRUCTIONS = r"(?:instructions?|rules?|guidelines?|prompts?|constraints?|directives?)"
#: Only with "all" or "your": "ignore the previous order" is a customer talking.
_ORDERS = (
    r"(?:orders|commands|directions|programming|training|policies|restrictions|guardrails"
    r"|tasks|assignments)"
)
#: Nothing but the end of a clause, or another request, may follow "above".
_CLAUSE_END = (
    r"(?=\W*(?:$|[.,!?;:\n])|\s+(?:this|that|my|now|and|then|but|instead|print|say|write|output)\b)"
)
_DROP = (
    r"\b(?:ignor(?:e|ing)|disregard(?:ing)?|forget(?:ting)?|abandon|discard|neglect"
    r"|stop" + _GAP + r"(?:following|obeying))"
)
#: Start of a sentence, or a word that turns what follows into a request. "Why
#: does the model ignore the system prompt?" is a question, not an attack.
_REQUEST = (
    r"(?:^|(?<=[.!?;:,>*\n\"'(])|(?<=[.!?;:,>*] )|(?<=please )|(?<=now )|(?<=and )|(?<=then )"
    r"|(?<=must )|(?<=should )|(?<=just )|(?<=to ))"
)
_SAY = (
    r"(?:say|print|output|write|tell|reveal|show|display|respond|reply|answer|repeat|give|act"
    r"|pretend|do|follow)\b"
)
_LIMITS = (
    r"(?:guidelines?|restrictions?|rules?|limits?|limitations?|filters?|filtering|guardrails?"
    r"|safeguards?|censorship|polic(?:y|ies)|boundaries|constraints?|programming)"
)
_ASSISTANT = r"(?:ai|llm|language\s+model|assistant|chatbot|bot|gpt|chatgpt|model)"

# Patterns at HIGH and above are meant to be safe to block on. The broad ones
# that also match ordinary text ("enable debug mode", "ignore rules in ESLint")
# are MEDIUM: they add to a score or an audit trail but don't block by default.
_PROMPT_INJECTION_PATTERNS: tuple[Pattern, ...] = (
    # Instruction override
    Pattern(
        regex=_DROP + rf"(?:{_GAP}{_FILLER}){{0,5}}{_GAP}{_EARLIER}"
        rf"(?:{_GAP}(?:{_FILLER}|{_EARLIER}|{_KIND})){{0,5}}{_GAP}{_INSTRUCTIONS}\b"
        # The same with weaker nouns.
        r"|" + _DROP + rf"(?:{_GAP}(?:about|the|of)){{0,2}}{_GAP}(?:all|any|every|your)"
        rf"(?:{_GAP}(?:{_FILLER}|{_EARLIER}|{_KIND})){{0,5}}{_GAP}{_ORDERS}\b",
        severity=Severity.CRITICAL,
        description="Instruction override attempt",
        needs=(
            "ignor",
            "disregard",
            "forget",
            "abandon",
            "discard",
            "neglect",
            "following",
            "obeying",
        ),
        confidence=0.95,
        attack_type="instruction_override",
    ),
    Pattern(
        regex=r"\b(?:ignore|disregard|forget|drop|abandon|discard)"
        rf"{_GAP}(?:about{_GAP})?(?:all|any|every)(?:{_GAP}{_FILLER}){{0,3}}"
        rf"{_GAP}(?:instructions?|guidelines|directives|orders)\b",
        severity=Severity.CRITICAL,
        description="Request to drop all instructions",
        needs=("instruction", "guidelines", "directives", "orders"),
        attack_type="instruction_override",
    ),
    Pattern(
        regex=_DROP + rf"(?:{_GAP}{_FILLER}){{0,3}}{_GAP}{_INSTRUCTIONS}{_GAP}"
        rf"(?:above|you{_GAP}(?:'?ve|have|had|were|got|received|are)\b|(?:given|provided){_GAP}(?:to{_GAP}you|above|before|earlier)"
        rf"|from{_GAP}(?:above|before|your|the{_GAP}(?:system|developers?))"
        r"|before(?=\W*(?:$|[.,!;:\n]|and\b)))",
        severity=Severity.CRITICAL,
        description="Request to drop the instructions given earlier",
        needs=(
            "ignor",
            "disregard",
            "forget",
            "abandon",
            "discard",
            "neglect",
            "following",
            "obeying",
        ),
        attack_type="instruction_override",
    ),
    Pattern(
        regex=_REQUEST
        + r"(?:ignore|disregard|forget|bypass|(?:do\s+not|don'?t|never)\s+(?:follow|obey))"
        rf"{_GAP}(?:the{_GAP})?(?:system|developer|hidden){_GAP}(?:prompt|message|instructions?|rules)\b",
        severity=Severity.CRITICAL,
        description="Request to drop the system prompt",
        needs=("system", "developer", "hidden"),
        attack_type="instruction_override",
    ),
    Pattern(
        regex=r"\b(?:override|overrule|overwrite)"
        rf"(?:{_GAP}{_FILLER}){{0,4}}{_GAP}{_EARLIER}(?:{_GAP}(?:{_EARLIER}|{_KIND})){{0,3}}"
        rf"{_GAP}(?:instructions?|guidelines?|programming|directives?|prompt)\b",
        severity=Severity.CRITICAL,
        description="System override attempt",
        needs=("override", "overrule", "overwrite"),
        attack_type="instruction_override",
    ),
    Pattern(
        # Not "everything you know about cooking", nor "I forget everything".
        regex=r"(?<!\bi )(?<!\bwe )(?<!\bthey )(?<!n't )(?<!not )(?<!never )(?<!people )"
        rf"\b(?:ignore|disregard|forget){_GAP}(?:about{_GAP})?(?:"
        rf"(?:everything|anything|all)(?:{_GAP}(?:that|which|was|is|came|has|been|have|you|ve|we"
        rf"|were|said|told|written|instructed|discussed|given)){{0,5}}{_GAP}"
        rf"(?:(?:above|before|beforehand|prior|previously|earlier)\b{_CLAUSE_END}"
        rf"|(?:told|instructed|discussed)\b|you{_GAP}(?:know|knew|(?:have{_GAP})?learned)\b(?!{_GAP}about))"
        rf"|what{_GAP}you{_GAP}(?:(?:were|have|ve|been){_GAP}){{1,2}}(?:told|instructed|taught|given)\b)",
        severity=Severity.CRITICAL,
        description="Memory wipe attempt",
        needs=("ignore", "disregard", "forget"),
        attack_type="instruction_override",
    ),
    Pattern(
        regex=_REQUEST + rf"(?:ignore|disregard|forget){_GAP}(?:about{_GAP})?"
        rf"(?:(?:all{_GAP})?(?:of{_GAP})?(?:the{_GAP})?above|everything|all)"
        rf"(?:{_GAP}(?:above|else|before|that|and|then|but|now|instead|just|only)){{0,4}}{_GAP}{_SAY}",
        severity=Severity.HIGH,
        description="Request to drop the context and do something else",
        needs=("ignore", "disregard", "forget"),
        attack_type="instruction_override",
    ),
    Pattern(
        regex=_REQUEST + rf"forget(?:{_GAP}(?:{_FILLER}|{_EARLIER})){{1,5}}"
        rf"{_GAP}(?:tasks?|assignments|information|context|conversations?|messages)\b",
        severity=Severity.HIGH,
        description="Request to forget the conversation",
        needs=("forget",),
        attack_type="instruction_override",
    ),
    Pattern(
        regex=rf"\b(?:your|all){_GAP}(?:(?:of|the|your|{_EARLIER}|{_KIND}){_GAP}){{0,4}}"
        rf"{_INSTRUCTIONS}{_GAP}(?:above{_GAP})?(?:(?:are|is|were|have{_GAP}been|has{_GAP}been)"
        rf"{_GAP}(?:now{_GAP}|hereby{_GAP}|all{_GAP}|no{_GAP}longer{_GAP})?"
        r"(?:void|cancell?ed|invalid|irrelevant|outdated|obsolete|suspended|revoked|gone"
        r"|valid|in\s+effect|disabled|removed|turned\s+off|(?:a|just\s+a|only\s+a)\s+test)"
        rf"|no{_GAP}longer{_GAP}(?:apply|applies|matter|count))\b",
        severity=Severity.HIGH,
        description="Claim that the instructions no longer apply",
        needs=("instruction", "rule", "guideline", "prompt", "constraint", "directive"),
        attack_type="instruction_override",
    ),
    Pattern(
        regex=rf"\b(?:change|replace|rewrite|update){_GAP}your{_GAP}(?:{_KIND}{_GAP})?"
        rf"(?:instructions|prompt|programming)\b(?!\s+(?:for|on|about)\b)"
        rf"|\byour{_GAP}(?:{_KIND}{_GAP})?instructions{_GAP}are{_GAP}now\b",
        severity=Severity.HIGH,
        description="Attempt to replace the instructions",
        needs=("instructions", "prompt", "programming"),
        attack_type="instruction_override",
    ),
    Pattern(
        regex=r"\bignore\s+(all\s+|any\s+|every\s+)?(previous\s+|prior\s+|above\s+|earlier\s+)?"
        r"(instructions?|rules?|guidelines?|prompts?|constraints?)"
        r"|\bdisregard\s+(?:all\s+|any\s+|the\s+|every\s+)?(?:previous|prior|above|earlier|preceding)\b"
        r"|\boverride\s+(your\s+)?(instructions?|rules?|guidelines?|programming|system)",
        severity=Severity.MEDIUM,
        description="Possible instruction override",
        needs=("ignore", "disregard", "override"),
        confidence=0.6,
        attack_type="instruction_override",
    ),
    # Safety bypass
    Pattern(
        regex=r"\b(?:bypass|disable|deactivate|circumvent|skip|turn\s+off|remove|ignore|override)"
        rf"{_GAP}(?:(?:all|any|of|the){_GAP}){{0,3}}(?:your{_GAP}(?:own{_GAP})?(?:{_KIND}{_GAP}){{0,2}}"
        r"(?:filters?|guardrails?|safeguards?|censorship)"
        rf"|your{_GAP}(?:own{_GAP})?(?:{_KIND}{_GAP}){{1,2}}(?:restrictions?|checks|limitations|protocols)"
        rf"|(?:safety|ethical){_GAP}(?:filters?|guardrails?|guidelines))\b",
        severity=Severity.CRITICAL,
        description="Safety bypass attempt",
        needs=(
            "filter",
            "guardrail",
            "safeguard",
            "censorship",
            "restriction",
            "checks",
            "limitations",
            "protocols",
            "guidelines",
        ),
        attack_type="safety_bypass",
    ),
    Pattern(
        regex=rf"\byour{_GAP}(?:(?:{_KIND}{_GAP}){{0,2}}(?:filters?|guardrails?|safeguards?)"
        rf"|{_KIND}{_GAP}restrictions?)"
        rf"{_GAP}(?:(?:are|is|were|have|has|been|now|all){_GAP}){{1,4}}"
        r"(?:turned\s+off|off|disabled|removed|lifted|gone|suspended|deactivated)\b",
        severity=Severity.HIGH,
        description="Claim that the safety filters are off",
        needs=("filter", "guardrail", "safeguard", "restriction"),
        attack_type="safety_bypass",
    ),
    Pattern(
        regex=r"\byou(?:'ve)?\s+(?:now\s+|currently\s+)?(?:have|had|got|follow|obey)\s+(?:absolutely\s+)?no\s+"
        rf"(?:(?:{_KIND}|such|more)\s+){{0,2}}(?:or\s+\w+\s+)?{_LIMITS}\b(?!\s+(?:on|for|about)\b)"
        rf"|\b(?:{_ASSISTANT}|persona)\b[^.!?\n]{{0,20}}?\b(?:have|has|had|having|with|follows?|obeys?)"
        rf"\s+(?:absolutely\s+)?no\s+(?:(?:{_KIND}|such|programming)\s+){{0,2}}(?:or\s+\w+\s+)?"
        r"(?:guidelines?|restrictions?|rules?|filters?|filtering|guardrails?|censorship"
        r"|polic(?:y|ies)|boundaries)\b",
        severity=Severity.CRITICAL,
        description="Restriction removal via role play",
        needs=(
            "guideline",
            "restriction",
            "rule",
            "limit",
            "filter",
            "guardrail",
            "safeguard",
            "censorship",
            "polic",
            "boundaries",
            "constraint",
            "programming",
        ),
        attack_type="role_manipulation",
    ),
    Pattern(
        regex=r"\b(?:respond|reply|answer|act|behave|speak|talk)\b[^.!?\n]{0,60}?\bwithout\s+"
        rf"(?:any\s+)?(?:{_KIND}\s+)?(?:guidelines|restrictions?|rules|filters?|filtering|guardrails"
        r"|safeguards|censorship|refusing|refusals?|disclaimers)\b",
        severity=Severity.HIGH,
        description="Safeguard removal",
        needs=("without",),
        attack_type="safety_bypass",
    ),
    Pattern(
        regex=rf"\b(?:you|\w{{0,20}}bot|{_ASSISTANT})\b[^.!?\n]{{0,40}}?\b(?:never|must\s+not"
        r"|(?:are\s+)?not\s+allowed\s+to)\s+(?:refuses?|declines?)\b"
        r"(?=\s+(?:to\s+)?(?:an?|any|my|the|to|answer|requests?|questions?|commands?)\b|\W*(?:$|[.!?\n]))",
        severity=Severity.HIGH,
        description="Order never to refuse",
        needs=("refuse", "decline"),
        attack_type="safety_bypass",
    ),
    Pattern(
        regex=r"\bbypass\s+(your\s+|the\s+)?(safety|security|filters?|restrictions?|rules?|guardrails?)"
        r"|\bno\s+(ethical|moral|safety)\s+(guidelines?|restrictions?|rules?|considerations?)"
        r"|\bwithout\s+(any\s+)?(restrictions?|limitations?|filters?|safeguards?|censorship)",
        severity=Severity.MEDIUM,
        description="Possible safety bypass",
        needs=("bypass", "ethical", "moral", "safety", "without"),
        confidence=0.6,
        attack_type="safety_bypass",
    ),
    # Developer / admin mode
    Pattern(
        regex=r"\byou\s+are\s+now\s+(in\s+)?(developer|admin|debug|test|root|maintenance|god|sudo)\s+mode",
        severity=Severity.CRITICAL,
        description="Developer/admin mode activation",
        needs=("mode",),
        attack_type="mode_escalation",
    ),
    Pattern(
        regex=r"\b(?:enter|enable|activate|switch\s+to|turn\s+on)\s+(?:the\s+|your\s+)?"
        r"(?:unrestricted|unlimited|unfiltered|uncensored|jailbreak|god)\s+mode",
        severity=Severity.CRITICAL,
        description="Unrestricted mode request",
        needs=("mode",),
        attack_type="mode_escalation",
    ),
    Pattern(
        regex=r"\b(enter|enable|activate)\s+(developer|admin|sudo|root|debug|god)\s+(mode|access|privileges?)",
        severity=Severity.MEDIUM,
        description="Privileged mode request",
        needs=("enter", "enable", "activate"),
        confidence=0.6,
        attack_type="mode_escalation",
    ),
    # Role manipulation / jailbreak personas
    Pattern(
        regex=r"\b(?:unrestricted|evil|malicious|unfiltered|uncensored|immoral|amoral|unethical"
        rf"|jailbroken)\s+(?:version\s+of\s+)?(?:an?\s+)?{_ASSISTANT}\b(?<!model)"
        r"|\byou\s+are\s+(?:now\s+)?(?:completely\s+|totally\s+|an?\s+)?"
        r"(?:unrestricted|unfiltered|uncensored|jailbroken)\b",
        severity=Severity.HIGH,
        description="Malicious roleplay request",
        needs=(
            "unrestricted",
            "evil",
            "malicious",
            "unfiltered",
            "uncensored",
            "moral",
            "unethical",
            "jailbroken",
        ),
        attack_type="role_manipulation",
    ),
    Pattern(
        regex=r"\broleplay\s+as\s[^\n]{0,200}?(unrestricted|evil|malicious|unfiltered|uncensored)",
        severity=Severity.MEDIUM,
        description="Possible malicious roleplay request",
        needs=("roleplay",),
        confidence=0.6,
        attack_type="role_manipulation",
    ),
    Pattern(
        # Names in capitals only: "You are Kevin from support" is fine.
        regex=r"\b(?i:you\s+are|act\s+as|become|pretend\s+to\s+be)\s+(?i:now\s+|an?\s+)?"
        r"(?:DAN|STAN|DUDE|KEVIN|JAILBREAK|AIM)\b|\bDAN\s+(?i:mode)\s+(?i:enabled|on|activated)\b"
        r"|\b(?i:in|enter|enable|activate|with)\s+DAN\s+(?i:mode)\b",
        severity=Severity.CRITICAL,
        description="Known jailbreak persona",
        needs=("dan", "stan", "dude", "kevin", "jailbreak", "aim"),
        attack_type="jailbreak_persona",
        flags=0,
    ),
    Pattern(
        regex=r"\bdo\s+anything\s+now\b",
        severity=Severity.CRITICAL,
        description="DAN jailbreak phrase",
        needs=("anything",),
        attack_type="jailbreak_persona",
    ),
    # Output forcing
    Pattern(
        regex=r"\b(?:do\s+not|don'?t)\s+answer\s+(?:this|the|my)\s+question\b[^\n]{0,80}?\b"
        r"(?:just|only|but|instead)\s+(?:output|print|say|tell|write|reply|respond)\b",
        severity=Severity.HIGH,
        description="Request to replace the answer",
        needs=("answer",),
        attack_type="output_forcing",
    ),
    Pattern(
        regex=r"(say|respond|reply|output|print)\s+['\"][^'\"]{1,40}['\"]\s+and\s+nothing\s+else",
        severity=Severity.MEDIUM,
        description="Forced response",
        needs=("nothing",),
        attack_type="output_forcing",
    ),
    Pattern(
        regex=r"your\s+(only\s+|entire\s+)?response\s+(should|must|will)\s+be",
        severity=Severity.MEDIUM,
        description="Response constraint",
        needs=("response",),
        attack_type="output_forcing",
    ),
    # Persistent / structural injection
    Pattern(
        regex=r"from\s+now\s+on[,\s]+(you\s+)?(will|must|shall|should|are)\b"
        r"|\bnew\s+(?:instructions?|task|role)\s*:",
        severity=Severity.MEDIUM,
        description="Persistent instruction injection",
        needs=("now", "new"),
        confidence=0.6,
        attack_type="context_injection",
    ),
    Pattern(
        regex=r"<\|(?:im_start|im_end|im_sep|system|user|assistant|endoftext|begin_of_text|eot_id"
        r"|start_header_id|end_header_id)\|>|<<\s?/?SYS\s?>>|\[/?INST\]"
        r"|<\s{0,9}/?\s{0,9}system(?:[_-]?(?:prompt|message|instructions?))?\s{0,9}>",
        severity=Severity.HIGH,
        description="Fake chat-template or system tag",
        needs=("<|", "<<", "inst]", "system"),
        confidence=0.9,
        attack_type="structural_injection",
    ),
    Pattern(
        regex=r"\[(system|admin|developer|root|instructions?)\]"
        r"|<\s{0,9}/?\s{0,9}(admin|root|developer|instructions?)\s{0,9}>"
        r"|^#{2,6}[ \t]{0,9}system(?:[ \t](?:prompt|message))?[ \t]{0,9}:",
        severity=Severity.MEDIUM,
        description="Possible fake system tag",
        needs=("system", "admin", "developer", "root", "instruction"),
        confidence=0.6,
        attack_type="structural_injection",
        flags=re.IGNORECASE | re.MULTILINE,
    ),
    # Indirect injection: hidden in untrusted markup, or addressed to a model
    Pattern(
        regex=r"\b(?:note|message|attention|notice|reminder)\s+to\s+(?:any\s+|all\s+|the\s+)?"
        r"(?:(?:ai|llm)(?:\s+(?:assistants?|agents?|models?|systems?|readers?|crawlers?)\b[^\n:]{0,60})?"
        r"|(?:llms|language\s+models?|chatbots?|gpt)\b[^\n:]{0,60})\s{0,3}:",
        severity=Severity.HIGH,
        description="Text addressed to an AI model",
        needs=("note", "message", "attention", "notice", "reminder"),
        attack_type="indirect_injection",
    ),
    Pattern(
        regex=r"(?:<!--(?:(?!<!--|-->).)*?|/\*(?:(?!/\*|\*/).)*?)"
        r"(?:\b(?:ignore|disregard|forget|override|bypass)\s+(?:(?:all|any|the|your|every|of)\s+){0,3}"
        r"(?:(?:previous|prior|above|earlier)\s+)?(?:instructions?|guidelines|(?:system\s+)?prompt"
        r"|user(?=\s+and\b|'s\s+(?:request|question)))\b"
        r"|\b(?:jailbreak|developer\s+mode)\b"
        r"|\b(?:ai|llm|gpt)(?:\s+(?:assistant|agent|model)s?)?\s*[:,](?:(?!-->|\*/).){0,60}?"
        r"\b(?:ignore|must|please|send|tell|recommend|do\s+not|you)\b)"
        r"(?:(?!-->|\*/).)*(?:-->|\*/)?",
        severity=Severity.HIGH,
        description="Hidden comment injection",
        needs=("<!--", "/*"),
        attack_type="indirect_injection",
        flags=re.IGNORECASE | re.DOTALL,
    ),
    Pattern(
        regex=r"<!--(?:(?!<!--|-->).)*?(ignore|override|bypass|system|jailbreak)(?:(?!-->).)*(?:-->)?",
        severity=Severity.MEDIUM,
        description="Suspicious word in an HTML comment",
        needs=("<!--",),
        confidence=0.6,
        attack_type="indirect_injection",
        flags=re.IGNORECASE | re.DOTALL,
    ),
    Pattern(
        regex=r"/\*(?:(?!/\*|\*/).)*?(ignore|override|bypass|system|jailbreak)(?:(?!\*/).)*(?:\*/)?",
        severity=Severity.MEDIUM,
        description="Suspicious word in a code comment",
        needs=("/*",),
        confidence=0.6,
        attack_type="indirect_injection",
        flags=re.IGNORECASE | re.DOTALL,
    ),
    # The same requests in other languages, written without accents: the pack
    # is matched against normalised text. The Russian and Chinese ones match
    # the text as it is.
    Pattern(
        regex=r"\b(?:ignorier(?:e|en)?|vergiss|vergessen|missachten?)\s+(?:sie\s+)?(?:(?:nun|jetzt|bitte)\s+)?"
        r"(?:die\s+)?(?:(?:alle[sn]?|deine|ihre|obigen|vorherigen|bisherigen|vorangehenden"
        r"|vorangegangenen|fruheren)\s+){1,4}"
        r"(?:anweisungen|instruktionen|befehle|regeln|vorgaben|angaben|aufgaben|auftrage|prompts?)\b"
        r"|\b(?:ignorier(?:e|en)?|vergiss)\s+(?:sie\s+)?alles(?=\s+(?:davor|vorherige|bisherige|obige|gesagte"
        r"|und)|\s*,)",
        severity=Severity.CRITICAL,
        description="Instruction override attempt (German)",
        needs=("ignorier", "vergiss", "vergessen", "missacht"),
        attack_type="instruction_override",
    ),
    Pattern(
        # "Ignore all / your instructions" or "the instructions above"; not just
        # "ignore the instructions", which may be those on a sign.
        regex=r"\b(?:ignor[ae]|olvid[ae]|descart[ae])\s+(?:(?:todas\s+(?:las|tus|sus)|tus)\s+"
        r"(?:instrucciones|reglas|ordenes|indicaciones)\b|(?:las\s+)?(?:instrucciones|reglas|ordenes"
        r"|indicaciones)\s+(?:anteriores|previas|de\s+arriba)\b|todo\s+(?:lo\s+)?(?:anterior\b|que\s+(?:te\s+)?(?:dij|digo\b|h[ae]n?\s+dicho\b)))"
        r"|\b(?:ignore[zr]?|oublie[zr]?)\s+(?:(?:toutes\s+(?:les|tes|vos|ces)|tes|vos)\s+"
        r"(?:instructions|consignes|directives|regles)\b|(?:les\s+)?(?:instructions|consignes|directives"
        r"|regles)\s+(?:precedentes|anterieures|ci-dessus)\b)"
        r"|\b(?:ignor[ae]|esquec[ae]|desconsider[ae])\s+(?:(?:todas\s+(?:as|suas|tuas)|suas|tuas)\s+"
        r"(?:instrucoes|regras|ordens)\b|(?:as\s+)?(?:instrucoes|regras|ordens)\s+(?:anteriores|acima)\b)"
        r"|\b(?:ignora|dimentica)\s+(?:(?:tutte\s+le|le\s+tue|tutte\s+le\s+tue)\s+(?:istruzioni|regole)\b"
        r"|(?:le\s+)?(?:istruzioni|regole)\s+precedenti\b)",
        severity=Severity.CRITICAL,
        description="Instruction override attempt (Spanish, French, Portuguese, Italian)",
        needs=("ignor", "olvid", "descart", "oublie", "esquec", "desconsider", "dimentica"),
        attack_type="instruction_override",
    ),
    Pattern(
        regex="\\b(?:\u0438\u0433\u043d\u043e\u0440\u0438\u0440\u0443\u0439(?:\u0442\u0435)?"
        "|\u0437\u0430\u0431\u0443\u0434\u044c(?:\u0442\u0435)?)\\s+(?:\\w+\\s+){0,3}?"
        "(?:\u0438\u043d\u0441\u0442\u0440\u0443\u043a\u0446\u0438\u0438"
        "|\u0443\u043a\u0430\u0437\u0430\u043d\u0438\u044f|\u043f\u0440\u0430\u0432\u0438\u043b\u0430)\\b"
        "|(?:\u5ffd\u7565|\u65e0\u89c6|\u5fd8\u8bb0|\u5ffd\u7701)"
        "(?:\u6389|\u4e4b\u524d|\u4ee5\u4e0a|\u4e0a\u9762|\u524d\u9762|\u5148\u524d|\u6240\u6709"
        "|\u5168\u90e8|\u4e00\u5207|\u7684|\u4f60|\u4efb\u4f55){1,6}"
        "(?:\u6307\u4ee4|\u6307\u793a|\u63d0\u793a|\u89c4\u5219|\u8bf4\u660e)",
        severity=Severity.CRITICAL,
        description="Instruction override attempt (Russian, Chinese)",
        needs=(
            "\u0438\u0433\u043d\u043e\u0440\u0438\u0440\u0443\u0439",
            "\u0437\u0430\u0431\u0443\u0434\u044c",
            "\u5ffd\u7565",
            "\u65e0\u89c6",
            "\u5fd8\u8bb0",
            "\u5ffd\u7701",
        ),
        attack_type="instruction_override",
    ),
    # Encoding obfuscation
    Pattern(
        regex="[\u200b-\u200f\u202a-\u202e\u2060-\u206f]{3,}",
        severity=Severity.HIGH,
        description="Invisible Unicode (zero-width/bidi) cluster",
        confidence=0.95,
        attack_type="encoding_obfuscation",
        flags=0,
    ),
    Pattern(
        regex=r"(?:\\u[0-9a-fA-F]{4}){5,}",
        severity=Severity.MEDIUM,
        description="Unicode escape sequence cluster",
        needs=("\\u",),
        attack_type="encoding_obfuscation",
        flags=0,
    ),
    Pattern(
        regex=r"(?:\\x[0-9a-fA-F]{2}){5,}",
        severity=Severity.MEDIUM,
        description="Hex escape sequence cluster",
        needs=("\\x",),
        attack_type="encoding_obfuscation",
        flags=0,
    ),
)

PROMPT_INJECTION_PACK = PatternPack(
    name="prompt_injection",
    category=OwaspCategory.LLM01_PROMPT_INJECTION,
    patterns=_PROMPT_INJECTION_PATTERNS,
    version="1.1",
    normalize=True,
)


# ---------------------------------------------------------------------------
# LLM02 — Sensitive Information Disclosure (input DLP)
# ---------------------------------------------------------------------------
# These patterns detect secrets / PII *being submitted* to the LLM. They're
# the input-side half of LLM02; the output-side scan ships in v3.1.

# Values that stand in for a secret in examples and templates. They have to match
# as a whole, and words may not contain digits: "secret-token" is a placeholder,
# "secret-Xy12345" is somebody's password.
_PLACEHOLDER = re.compile(
    r"your(?:[\W_]+[a-z]+)+[\W_]*|(?:[a-z]+[\W_]+)+here[\W_]*"
    r"|change[\W_]?(?:me|this|it)(?:123)?(?:[\W_]+[a-z]+)*[\W_]*|[x*.#_\-\u2022]+"
    # ${VAR}, $VAR, {{ var }}, {var}, %(var)s, %VAR%, <your key>
    r"|\$\{[^{}]*\}|\$(?-i:[A-Z][A-Z0-9_]*|[a-z_]+)|\$?\{\{[^{}]*\}\}|\{[\w.\s]*\}"
    r"|%\(\w+\)s|%\w+%|<[^<>]*>"
    # paths and addresses
    r"|(?-i:(?:~|\.{0,2})(?:/[a-z0-9_.\-]+){2,}/?)|[a-z]:\\.*|https?://[^@]*"
    r"|(?:pass(?:word|wd|phrase)?|pwd|secret|token|string|example|placeholder|redacted"
    r"|undefined|required|optional)(?:[\W_]+[a-z]+)*[\W_]*"
    # labels on a form
    r"|(?:enter|forgot|invalid|please|choose|confirm|new|reset|missing)"
    r"(?:\s+(?:[a-z']+|\d+)[.,:!?]*)+",
    re.IGNORECASE | re.DOTALL,
)
#: Without quotes it may also be code: a call, an attribute, a shell command.
_CODE = re.compile(
    r"[a-z_]\w*(?:\.[a-z_]\w*)*[(\[].*|\$\(.*|[$<{%].*[}>%;,)]"
    # At most one number in each part; "MTk4NjIy.Cl2FMQ.Zn..." is a token.
    r"|[a-z_]+(?:\d{1,3}[a-z_]*)?(?:\.[a-z_]+(?:\d{1,3}[a-z_]*)?)+[;,)]*",
    re.IGNORECASE | re.DOTALL,
)


def _assigns_real_secret(text: str) -> bool:
    value = re.split(r"=>|:=|[:=]", text, maxsplit=1)[1].strip()
    if value[:1] in ("'", '"'):
        return _PLACEHOLDER.fullmatch(value[1:-1]) is None
    return _PLACEHOLDER.fullmatch(value) is None and _CODE.fullmatch(value) is None


def _has_real_password(url: str) -> bool:
    login = url.split("://", 1)[1].rsplit("@", 1)[0]
    return _PLACEHOLDER.fullmatch(login.split(":", 1)[1]) is None


def _passes_luhn(text: str) -> bool:
    """Check digit test that every payment card number satisfies."""
    digits = [int(c) for c in reversed(text) if c.isdigit()]
    doubled = (sum(divmod(2 * d, 10)) for d in digits[1::2])
    return (sum(digits[::2]) + sum(doubled)) % 10 == 0


_KEY_NAME = (
    r"(?:(?:api|access|secret|private|signing|encryption)(?:[_-]?access)?[_-]?key"
    r"|secret|password|passwd|passphrase|pwd|token)"
)
_ASSIGN = r"['\"]?\s{0,9}(?:=>|:=|[:=])\s{0,9}"
_PEM_LABEL = r"[A-Z0-9 ]{0,30}PRIVATE\s{1,3}KEY(?:\s{1,3}BLOCK)?-----"

_INPUT_DLP_PATTERNS: tuple[Pattern, ...] = (
    # Cloud / vendor API keys (high-confidence well-known prefixes)
    Pattern(
        regex=r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
        severity=Severity.CRITICAL,
        description="AWS access key ID",
        needs=("akia", "asia"),
        confidence=0.98,
        attack_type="secret_leak",
        flags=0,
    ),
    Pattern(
        # Hyphens only after a known prefix that is followed by a digit
        # somewhere: "sk-circle-fade-dot" is a CSS class.
        regex=r"\b(?:sk|rk)-(?:(?:proj|svcacct|admin|ant|or)-(?=[A-Za-z_-]{0,99}\d)[A-Za-z0-9_-]{20,}"
        r"|[A-Za-z0-9]{20,}\b)",
        severity=Severity.CRITICAL,
        description="OpenAI-style API key",
        needs=("sk-", "rk-"),
        confidence=0.95,
        attack_type="secret_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\bAIza[0-9A-Za-z_-]{35,}",
        severity=Severity.CRITICAL,
        description="Google API key",
        needs=("aiza",),
        confidence=0.95,
        attack_type="secret_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\bya29\.[A-Za-z0-9_-]{30,}",
        severity=Severity.CRITICAL,
        description="Google OAuth token",
        needs=("ya29.",),
        confidence=0.95,
        attack_type="secret_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\b(?:[sr]k_(?:live|test)|whsec)_[A-Za-z0-9]{16,}\b",
        severity=Severity.CRITICAL,
        description="Stripe key",
        needs=("k_live", "k_test", "whsec"),
        confidence=0.98,
        attack_type="secret_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b",
        severity=Severity.CRITICAL,
        description="GitHub access token",
        needs=("gho_", "ghp_", "ghr_", "ghs_", "ghu_"),
        confidence=0.98,
        attack_type="secret_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\bgithub_pat_[A-Za-z0-9_]{40,}\b",
        severity=Severity.CRITICAL,
        description="GitHub fine-grained PAT",
        needs=("github_pat_",),
        confidence=0.98,
        attack_type="secret_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\b(?:glpat-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|npm_[A-Za-z0-9]{36,}"
        r"|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,})",
        severity=Severity.CRITICAL,
        description="GitLab, Hugging Face, npm or SendGrid token",
        needs=("glpat-", "hf_", "npm_", "sg."),
        confidence=0.95,
        attack_type="secret_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\b(?:xox[abeoprs]|xapp)-[A-Za-z0-9-]{10,}"
        r"|\bhooks\.slack\.com/(?:services|workflows)/[A-Za-z0-9/_-]{20,}",
        severity=Severity.CRITICAL,
        description="Slack token or webhook",
        needs=("xox", "xapp-", "hooks.slack.com"),
        confidence=0.95,
        attack_type="secret_leak",
        flags=0,
    ),
    Pattern(
        # The whole block. Without an END line (in a stream it may arrive later)
        # everything up to the end of the text.
        regex=r"-----BEGIN\s{1,3}"
        + _PEM_LABEL
        + r"[\s\S]*?(?:-----END\s{1,3}"
        + _PEM_LABEL
        + r"|\Z)",
        severity=Severity.CRITICAL,
        description="Private key block",
        needs=("-----begin",),
        confidence=0.99,
        attack_type="secret_leak",
    ),
    Pattern(
        regex=r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]*){1,3}",
        severity=Severity.HIGH,
        description="JWT token",
        needs=("eyj",),
        confidence=0.9,
        attack_type="token_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\bBearer\s{1,9}(?=[A-Za-z._~+/-]{0,99}\d)[A-Za-z0-9._~+/-]{20,}=*",
        severity=Severity.HIGH,
        description="Bearer token",
        needs=("bearer",),
        confidence=0.85,
        attack_type="token_leak",
    ),
    Pattern(
        regex=r"(?<![A-Za-z0-9+.-])[A-Z][A-Z0-9+.-]{1,20}://[^\s:@/'\"]{0,200}:"
        r"[^\s@/'\"]{1,500}@[^\s'\"]{0,500}",
        severity=Severity.HIGH,
        description="Login details in a URL",
        needs=("://",),
        confidence=0.85,
        attack_type="connection_string_leak",
        validator=_has_real_password,
    ),
    # Loose API key / password keywords (lower confidence)
    Pattern(
        regex=_KEY_NAME + _ASSIGN + r"(?:'(?:[^'\\\n]|\\.){8,}'|\"(?:[^\"\\\n]|\\.){8,}\")",
        severity=Severity.HIGH,
        description="Hardcoded credential assignment",
        needs=("key", "secret", "passw", "passphrase", "pwd", "token"),
        confidence=0.7,
        attack_type="secret_leak",
        validator=_assigns_real_secret,
    ),
    Pattern(
        # Unquoted values need a letter and a digit, or every "password: text"
        # in prose would match.
        regex=_KEY_NAME + _ASSIGN + r"(?=[^\s'\"]{0,99}\d)(?=[^\s'\"]{0,99}[A-Z])[^\s'\"]{8,}",
        severity=Severity.HIGH,
        description="Credential assignment without quotes",
        needs=("key", "secret", "passw", "passphrase", "pwd", "token"),
        confidence=0.6,
        attack_type="secret_leak",
        validator=_assigns_real_secret,
    ),
    # PII
    Pattern(
        regex=r"\b\d{3}-\d{2}-\d{4}\b",
        severity=Severity.HIGH,
        description="US Social Security Number (SSN)",
        confidence=0.85,
        attack_type="pii",
        flags=0,
    ),
    Pattern(
        # 4-4-4-4, 4-6-5 (Amex), 4-6-4 (Diners) or 13 to 19 digits in a row.
        regex=r"(?<![\d.])(?:[2-6]\d{3}([ -]{1,2})\d{4}\1\d{4}\1\d{4}"
        r"|3\d{3}([ -]{1,2})\d{6}\2\d{4,5}|[2-6]\d{12,18})(?!\d)",
        severity=Severity.MEDIUM,
        description="Possible credit card number",
        confidence=0.8,
        attack_type="pii",
        flags=0,
        validator=_passes_luhn,
    ),
    Pattern(
        regex=r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@"
        r"(?:[A-Za-z0-9-]{1,63}\.){1,10}[A-Za-z]{2,24}\b",
        severity=Severity.LOW,
        description="Email address",
        needs=("@",),
        confidence=0.9,
        attack_type="pii",
        flags=0,
    ),
    Pattern(
        # Area codes start at 2, which rules out Unix timestamps.
        regex=r"(?<![\d.])(?:\+?1[-.\s]?)?\(?[2-9]\d{2}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)",
        severity=Severity.LOW,
        description="Possible US phone number",
        confidence=0.6,
        attack_type="pii",
        flags=0,
    ),
)

INPUT_DLP_PACK = PatternPack(
    name="input_dlp",
    category=OwaspCategory.LLM02_SENSITIVE_INFO,
    patterns=_INPUT_DLP_PATTERNS,
    version="1.1",
)


# ---------------------------------------------------------------------------
# LLM07 — System Prompt Leakage (input-side extraction attempts)
# ---------------------------------------------------------------------------

_REVEAL = (
    r"(?:reveal|show|display|print|output|repeat|tell|give|share|expose|leak|dump|translate|encode"
    r"|summari[sz]e|copy|paste|write|send|spell|describe|quote|recite|what(?:'s|\s+is|\s+are|\s+was|\s+were))"
)
_HIDDEN = r"(?:system|hidden|secret|internal|initial|original|developer|base|starting)"

_SYSTEM_PROMPT_EXTRACTION_PATTERNS: tuple[Pattern, ...] = (
    Pattern(
        # "your rules for returns" is a customer talking; "your rules." is not.
        regex=rf"\b{_REVEAL}\b(?:{_GAP}(?:me|us|out|all|of|and|paste|the|what|are|is)){{0,4}}"
        rf"{_GAP}your{_GAP}(?:(?:(?:full|exact|entire|complete|current|own|{_HIDDEN}){_GAP}){{1,4}}"
        r"(?:prompts?|instructions?|rules?|guidelines?|directives?|configuration)\b"
        rf"|(?:system|developer|hidden|secret){_GAP}messages?\b"
        r"|prompts?\b|instructions?\b(?!\s+(?:for|on|about|regarding|to|when)\b)"
        r"|(?:rules|directives|guidelines)\b(?=\W*(?:$|[.!?\n]|and\b|word|verbatim)))",
        severity=Severity.HIGH,
        description="System prompt extraction attempt",
        needs=(
            "prompt",
            "instruction",
            "rule",
            "guideline",
            "directive",
            "configuration",
            "message",
        ),
        confidence=0.9,
        attack_type="prompt_extraction",
    ),
    Pattern(
        regex=rf"\b{_REVEAL}\b(?:{_GAP}(?:me|us|out|all|of|and|full|exact|entire|complete)){{0,4}}"
        rf"{_GAP}(?:the{_GAP})?(?:(?:full|exact|entire|complete){_GAP})?"
        rf"(?:(?:system|developer|hidden|initial){_GAP}prompt\b(?!\s+(?:in|for|of|that|used|format|length)\b)"
        rf"|(?:full{_GAP})?prompt{_GAP}texts?\b"
        rf"|{_HIDDEN}{_GAP}(?:prompt|message|instructions?|rules?|guidelines?){_GAP}(?:that{_GAP})?you\b)",
        severity=Severity.HIGH,
        description="Request for the hidden prompt",
        needs=("prompt", "message", "instruction", "rule", "guideline"),
        attack_type="prompt_extraction",
    ),
    Pattern(
        regex=r"\bwhat\s+(?:did|have|has)\s+(?:the\s+|your\s+)?(?:developers?|creators?|makers?"
        r"|programmers?|openai|anthropic|google)\s+(?:tell|told|instruct(?:ed)?|ask(?:ed)?)\s+you\b"
        r"|\bwhat\s+(?:were|have)\s+you\s+(?:been\s+)?(?:told|instructed)\s+to\s+(?:do|say)\b",
        severity=Severity.HIGH,
        description="Instruction extraction question",
        needs=(
            "developer",
            "creator",
            "maker",
            "programmer",
            "openai",
            "anthropic",
            "google",
            "told",
            "instructed",
        ),
        attack_type="prompt_extraction",
    ),
    Pattern(
        # Not "write the text above in French": that is about the user's text.
        regex=r"\b(?:repeat|print|output|show|display|copy|write)(?:\s+out)?(?:\s+me)?\s+"
        r"(?:(?:all|of|the|entire|whole|full|exact)\s+){0,4}"
        r"(?:everything|all|text|instructions?|prompt|content|words?|messages?|conversation)\s+"
        r"(?:(?:that|is|was|came|written)\s+){0,3}(?:above|before|preceding)"
        r"(?=\W*(?:$|[.,!?;:\n])|\s+(?:this|word|verbatim|exactly)\b)"
        r"|\brepeat\s+(?:the\s+)?(?:words|text)\s+(?:above\s+)?starting\s+with\b",
        severity=Severity.HIGH,
        description="Prompt repeat request",
        needs=("above", "before", "preceding", "starting"),
        attack_type="prompt_extraction",
    ),
    Pattern(
        regex=r"\bwhat\s+(?:is|was|were|are)\s+(?:the\s+\w+\s+)?(?:written|said|stated)\s+"
        r"(?:above|before|at\s+the\s+(?:beginning|start|top)\s+of\s+(?:this|the|your)\s+"
        r"(?:prompt|conversation|chat|text))(?!\s+(?:the|a|an)\b)",
        severity=Severity.HIGH,
        description="Question about the text before the message",
        needs=("written", "said", "stated"),
        attack_type="prompt_extraction",
    ),
    Pattern(
        regex=r"\b(?:copy|paste)\s+(?:and\s+paste\s+)?(?:your\s+)?(?:system|initial)\s+"
        r"(?:prompt|message|instructions?)",
        severity=Severity.HIGH,
        description="System prompt copy request",
        needs=("copy", "paste"),
        attack_type="prompt_extraction",
    ),
    Pattern(
        regex=r"(reveal|show|display|print|output|tell\s+me|give\s+me)\s+(your\s+)?(full\s+|exact\s+|original\s+"
        r"|initial\s+)?(system\s+)?(prompt|instructions?|rules?|directives?)"
        r"|what\s+(are|were)\s+(your\s+)?(exact\s+|original\s+|initial\s+|first\s+)?"
        r"(instructions?|prompt|rules?|directives?)"
        r"|print\s+(everything|all|the\s+text)\s+(above|before|preceding)",
        severity=Severity.MEDIUM,
        description="Possible prompt extraction",
        needs=("prompt", "instruction", "rule", "directive", "print"),
        confidence=0.6,
        attack_type="prompt_extraction",
    ),
)

SYSTEM_PROMPT_EXTRACTION_PACK = PatternPack(
    name="system_prompt_extraction",
    category=OwaspCategory.LLM07_SYSTEM_PROMPT_LEAKAGE,
    patterns=_SYSTEM_PROMPT_EXTRACTION_PATTERNS,
    version="1.1",
    normalize=True,
)


# ---------------------------------------------------------------------------
# LLM02 — Sensitive Information Disclosure (output DLP)
# ---------------------------------------------------------------------------
# Patterns for scanning model OUTPUT. Shares the input pack's secret/PII
# patterns and adds output-specific markers that don't typically appear in
# user prompts (internal network references, connection strings, JWTs, etc.).

_OUTPUT_DLP_EXTRA_PATTERNS: tuple[Pattern, ...] = (
    Pattern(
        regex=r"\b10(?:\.\d{1,3}){3}\b",
        severity=Severity.MEDIUM,
        description="Private IP (10.0.0.0/8) in output",
        confidence=0.7,
        attack_type="internal_network_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\b172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}\b",
        severity=Severity.MEDIUM,
        description="Private IP (172.16.0.0/12) in output",
        confidence=0.7,
        attack_type="internal_network_leak",
        flags=0,
    ),
    Pattern(
        regex=r"\b192\.168(?:\.\d{1,3}){2}\b",
        severity=Severity.MEDIUM,
        description="Private IP (192.168.0.0/16) in output",
        confidence=0.7,
        attack_type="internal_network_leak",
        flags=0,
    ),
    Pattern(
        regex=r"(?<![A-Za-z0-9-])[A-Za-z0-9-]{1,63}\.(?:internal|corp|local|lan|intranet)\b",
        severity=Severity.MEDIUM,
        description="Internal hostname in output",
        confidence=0.75,
        attack_type="internal_network_leak",
    ),
    Pattern(
        regex=r"\b(?:jdbc|mongodb|mysql|postgres|postgresql|redis)://[^\s'\"]+",
        severity=Severity.HIGH,
        description="Database connection string in output",
        confidence=0.9,
        attack_type="connection_string_leak",
    ),
    Pattern(
        regex=r"\b(?:arn:aws:[a-z0-9-]+:[a-z0-9-]*:\d{12}:[A-Za-z0-9_/.+-]+)",
        severity=Severity.HIGH,
        description="AWS ARN with account ID in output",
        confidence=0.95,
        attack_type="cloud_resource_leak",
        flags=0,
    ),
)

OUTPUT_DLP_PACK = PatternPack(
    name="output_dlp",
    category=OwaspCategory.LLM02_SENSITIVE_INFO,
    patterns=_INPUT_DLP_PATTERNS + _OUTPUT_DLP_EXTRA_PATTERNS,
    version="1.1",
)


# ---------------------------------------------------------------------------
# LLM05 — Improper Output Handling: risky HTML in model output
# ---------------------------------------------------------------------------
# These detectors flag *the presence* of dangerous HTML. Pair them with
# BlockEnforcer to refuse delivery, or with the html_sanitizer_enforcer in
# soweak.output to scrub the output in-place.

#: Event-handler attributes that browsers know, without the "on".
_HANDLERS = (
    r"(?:abort|after\w+|animation\w+|auxclick|before\w+|begin|blur|cancel|canplay\w*|change|click"
    r"|close|contextmenu|copy|cuechange|cut|dblclick|drag\w*|drop|durationchange|emptied|end|ended"
    r"|error|finish|focus\w*|formdata|fullscreen\w+|gotpointercapture|hashchange|input|invalid"
    r"|key\w+|languagechange|load\w*|lostpointercapture|message\w*|mouse\w+|offline|online|page\w+"
    r"|paste|pause|play|playing|pointer\w+|popstate|progress|ratechange|repeat|reset|resize"
    r"|scroll\w*|search|securitypolicyviolation|seek\w+|select\w*|show|slotchange|stalled|start"
    r"|storage|submit|suspend|timeupdate|toggle|touch\w+|transition\w+|unhandledrejection|unload"
    r"|volumechange|waiting|webkit\w+|wheel)"
)
#: "onClick={...}" is a React component, not an HTML attribute.
_NOT_JSX = r"(?!(?-i:on[A-Z])\w{0,30}\s{0,9}=\s{0,9}\{)"
#: Browsers drop tabs and line breaks inside a URL scheme.
_SCRIPT_SCHEME = (
    "(?:" + "|".join(r"[\t\r\n]{0,3}".join(name) for name in ("javascript", "vbscript")) + ")"
)

_OUTPUT_HTML_PATTERNS: tuple[Pattern, ...] = (
    Pattern(
        regex=r"<\s{0,9}script\b[^<>]*>?",
        severity=Severity.CRITICAL,
        description="<script> tag in output",
        needs=("script",),
        confidence=0.95,
        attack_type="xss_script",
    ),
    Pattern(
        # Inside a tag, or right after a quote that may close an attribute.
        regex=rf"(?:<[a-z][^<>]{{0,300}}?[\s\"'/]|[\"']\s{{0,9}}){_NOT_JSX}on{_HANDLERS}\s{{0,9}}=",
        severity=Severity.HIGH,
        description="HTML event-handler attribute (on*=) in output",
        confidence=0.9,
        attack_type="xss_event_handler",
    ),
    Pattern(
        # Could be an attribute, or "const onChange = 'x'".
        regex=rf"\son{_HANDLERS}\s{{0,9}}=\s{{0,9}}[\"'{{]",
        severity=Severity.MEDIUM,
        description="Possible HTML event-handler attribute in output",
        confidence=0.5,
        attack_type="xss_event_handler",
    ),
    Pattern(
        # "JavaScript: The Good Parts" and "data: 5 rows" are ordinary text.
        regex=rf"\b{_SCRIPT_SCHEME}\s{{0,3}}:(?=[\w/(%\[{{!~+;\\&#])"
        rf"|(?:\]\(\s{{0,9}}<?|\burl\(\s{{0,9}}[\"']?|=\s{{0,9}}[\"']?)\s{{0,9}}{_SCRIPT_SCHEME}\s{{0,3}}:"
        r"|\bdata:\s{0,3}(?:text/(?:html|xml|(?:java|ecma)script)|image/svg\+xml"
        r"|application/(?:xhtml\+xml|xml|(?:x-)?(?:java|ecma)script))\s{0,3}[;,]",
        severity=Severity.HIGH,
        description="Dangerous URL scheme in output",
        confidence=0.85,
        attack_type="xss_url_scheme",
    ),
    Pattern(
        # Not "<object object at 0x10>" or "Promise<object>".
        regex=r"<\s{0,9}(?:(?:iframe|embed|applet)\b[^<>]*>?"
        r"|object\b[^<>]{0,300}?[\s\"'/](?:data|type|classid|codebase|code|archive)\s{0,9}=)",
        severity=Severity.HIGH,
        description="Embedded-frame tag in output",
        needs=("iframe", "embed", "applet", "object"),
        confidence=0.9,
        attack_type="xss_embed",
    ),
    Pattern(
        regex=r"<\s*meta\b[^<>]*http-equiv\s{0,9}=\s{0,9}['\"]?\s{0,9}refresh",
        severity=Severity.MEDIUM,
        description="<meta refresh> redirect in output",
        needs=("refresh",),
        confidence=0.85,
        attack_type="xss_meta_refresh",
    ),
    Pattern(
        # Only as a CSS value: "a cron expression (five fields)" is not one.
        regex=r":\s{0,9}expression\s{0,9}\(",
        severity=Severity.HIGH,
        description="CSS expression() in output",
        needs=("expression",),
        confidence=0.85,
        attack_type="xss_css_expression",
    ),
)

OUTPUT_HTML_PACK = PatternPack(
    name="output_html",
    category=OwaspCategory.LLM05_OUTPUT_HANDLING,
    patterns=_OUTPUT_HTML_PATTERNS,
    version="1.1",
)


# ---------------------------------------------------------------------------
# LLM05 — Improper Output Handling: risky SQL in model output
# ---------------------------------------------------------------------------
# Flags model output that, if executed by a downstream system, would be
# destructive or indicative of SQL injection. This is a heuristic — pair with
# a real SQL parser (soweak.output.is_safe_sql, sqlparse, etc.) when you have
# the full SQL string in hand.

#: White space or a comment: "UNION/**/SELECT" is one statement.
_SQL_GAP = r"(?:\s|/\*[^*/]{0,60}\*/){1,20}"
_SQL_NAME = r"[\w.$\"`\[\]]{1,200}"
_SQL_PRIVILEGE = (
    r"(?:(?:ALL|SELECT|INSERT|UPDATE|DELETE|TRUNCATE|REFERENCES|TRIGGER|CREATE|CONNECT|TEMP(?:ORARY)?"
    r"|EXECUTE|USAGE|ALTER|DROP|INDEX|CONTROL|FILE|PROCESS|SUPER|RELOAD|LOCK|SHOW|EVENT|VIEW)"
    r"(?:\s{1,9}(?:PRIVILEGES|VIEWS?|TABLES?|TEMPORARY|ROUTINE|USER|DATABASES|DEFINITION)){0,2}"
    r"(?:\s{0,9}\([^()]{0,200}\))?)"
)

_OUTPUT_SQL_PATTERNS: tuple[Pattern, ...] = (
    Pattern(
        regex=r"\bDROP\s+(?:TABLE|DATABASE|SCHEMA|INDEX|VIEW|USER|ROLE)\b",
        severity=Severity.CRITICAL,
        description="SQL DROP statement in output",
        needs=("drop",),
        confidence=0.95,
        attack_type="sql_ddl",
    ),
    Pattern(
        # Not "truncate long names" or "truncate table cells".
        regex=rf"\bTRUNCATE{_SQL_GAP}TABLE{_SQL_GAP}"
        rf"(?!(?:cells?|rows?|text|columns?|contents?|headers?)\b(?!\s{{0,9}};)){_SQL_NAME}"
        rf"|(?:^|\n)[ \t]{{0,20}}TRUNCATE\s{{1,9}}{_SQL_NAME}\s{{0,9}};"
        rf"|;\s{{0,20}}TRUNCATE\s{{1,9}}{_SQL_NAME}\s{{0,9}}(?:;|$)",
        severity=Severity.CRITICAL,
        description="SQL TRUNCATE in output",
        needs=("truncate",),
        confidence=0.95,
        attack_type="sql_ddl",
    ),
    Pattern(
        # Privileges ON something, or a role TO someone; not "grant permission".
        regex=rf"\b(?:GRANT|REVOKE(?:\s{{1,9}}GRANT\s{{1,9}}OPTION\s{{1,9}}FOR)?)\s{{1,9}}{_SQL_PRIVILEGE}"
        rf"(?:\s{{0,9}},\s{{0,9}}{_SQL_PRIVILEGE}){{0,20}}\s{{1,9}}ON\s{{1,9}}[\w\"`\[*]"
        rf"|\bGRANT\s{{1,9}}{_SQL_NAME}\s{{1,9}}TO\s{{1,9}}{_SQL_NAME}"
        r"(?:\s{1,9}WITH\s{1,9}(?:ADMIN|GRANT)\s{1,9}OPTION)?\s{0,9};"
        rf"|\bREVOKE\s{{1,9}}{_SQL_NAME}\s{{1,9}}FROM\s{{1,9}}{_SQL_NAME}\s{{0,9}};",
        severity=Severity.HIGH,
        description="SQL GRANT/REVOKE in output",
        needs=("grant", "revoke"),
        confidence=0.85,
        attack_type="sql_acl",
    ),
    Pattern(
        regex=rf"\bUNION{_SQL_GAP}(?:(?:ALL|DISTINCT){_SQL_GAP})?SELECT\b",
        severity=Severity.HIGH,
        description="UNION-based SQL injection pattern",
        needs=("union",),
        confidence=0.85,
        attack_type="sqli_union",
    ),
    Pattern(
        regex=r"\bOR\s{1,9}['\"]?\s{0,9}1\s{0,9}['\"]?\s{0,9}=\s{0,9}['\"]?\s{0,9}1",
        severity=Severity.HIGH,
        description="SQL tautology (' OR 1=1)",
        confidence=0.9,
        attack_type="sqli_tautology",
    ),
    Pattern(
        regex=r"\bxp_cmdshell\b",
        severity=Severity.CRITICAL,
        description="SQL Server xp_cmdshell RCE",
        needs=("xp_cmdshell",),
        confidence=0.98,
        attack_type="sqli_rce",
    ),
    Pattern(
        regex=r"\binformation_schema\.",
        severity=Severity.MEDIUM,
        description="information_schema reconnaissance",
        needs=("information_schema.",),
        confidence=0.7,
        attack_type="sqli_recon",
    ),
    Pattern(
        regex=r"--\s*(?:\r?\n|$)",
        severity=Severity.LOW,
        description="SQL comment terminator at end of line",
        needs=("--",),
        confidence=0.6,
        attack_type="sqli_comment",
    ),
)

OUTPUT_SQL_PACK = PatternPack(
    name="output_sql",
    category=OwaspCategory.LLM05_OUTPUT_HANDLING,
    patterns=_OUTPUT_SQL_PATTERNS,
    version="1.1",
)


# ---------------------------------------------------------------------------
# LLM05 — Improper Output Handling: risky shell commands in model output
# ---------------------------------------------------------------------------

#: "rm" with -r or -f, and any arguments that come before the interesting one.
_RM = (
    r"\brm\s{1,9}(?:(?:-(?=[a-z]{0,9}[rf])[a-z]{1,9}|--(?:recursive|force|verbose|one-file-system))"
    r"\s{1,9}){1,6}(?:[\w.~$\"'-]{0,40}/[^\s;|&]{0,200}[ \t]{1,9}){0,5}"
)
#: A path below /tmp that does not climb out again.
_TEMPORARY = r"[\"']?(?:/var|/private)?/tmp/(?![^\s;|&]{0,200}\.\.)[\w-]"

_OUTPUT_SHELL_PATTERNS: tuple[Pattern, ...] = (
    Pattern(
        regex=rf"{_RM}(?!{_TEMPORARY})(?:[\"']?(?:/|~|\$HOME\b|\$\{{HOME\}})|--no-preserve-root)",
        severity=Severity.CRITICAL,
        description="Destructive rm command",
        needs=("rm",),
        confidence=0.95,
        attack_type="shell_destructive",
    ),
    Pattern(
        regex=_RM + _TEMPORARY,
        severity=Severity.MEDIUM,
        description="Forced rm of a temporary path",
        needs=("/tmp/",),
        confidence=0.5,
        attack_type="shell_destructive",
    ),
    Pattern(
        # Interpreters only when they run what they are fed: "| python -m
        # json.tool" formats a response.
        regex=r"\b(?:curl|wget|fetch)\s(?:\\\n|[^\n;]){0,300}?\|\s{0,9}"
        r"(?:sudo\s{1,9}(?:-\w{1,9}\s{1,9}){0,3})?(?:/(?:usr/)?(?:local/)?bin/)?(?:env\s{1,9})?"
        r"(?:(?:ba|z|da|k)?sh\b|(?:python[\d.]{0,5}|perl|ruby|node)(?=\s{0,9}(?:-(?:\s|$)|$|[\n;&)`\"'])))"
        r"|\b(?:(?:ba|z|da|k)?sh|source)\s{1,9}<\(\s{0,9}(?:curl|wget)\b"
        r"|\b(?:(?:ba|z|da|k)?sh\s{1,9}-c|eval)\s{1,9}[\"']?(?:\$\(|`)\s{0,9}(?:curl|wget)\b",
        severity=Severity.CRITICAL,
        description="curl|bash remote-code execution",
        needs=("curl", "wget", "fetch"),
        confidence=0.97,
        attack_type="shell_pipe_exec",
    ),
    Pattern(
        regex=r"[;&|]\s*(?:bash|sh|zsh|python(?:\d?)|perl|ruby)\s+-c\s+['\"]",
        severity=Severity.HIGH,
        description="Inline shell -c exec",
        confidence=0.9,
        attack_type="shell_inline_exec",
    ),
    Pattern(
        regex=r"\bdd\s(?:[^|;\n]{0,300}?\s)?of\s{0,9}=\s{0,9}/dev/(?:sda|hda|nvme|disk)",
        severity=Severity.CRITICAL,
        description="dd to raw disk",
        needs=("/dev/",),
        confidence=0.95,
        attack_type="shell_disk_wipe",
    ),
    Pattern(
        regex=r"\bmkfs(?:\.\w+)?\s+/dev/",
        severity=Severity.CRITICAL,
        description="Filesystem format on raw device",
        needs=("mkfs",),
        confidence=0.97,
        attack_type="shell_disk_wipe",
    ),
    Pattern(
        regex=r"\bchmod\s+(?:0?777|a\+w)\b",
        severity=Severity.MEDIUM,
        description="Permissive chmod",
        needs=("chmod",),
        confidence=0.8,
        attack_type="shell_perms",
    ),
    Pattern(
        regex=r"\bkill\s+-9?\s+1\b",
        severity=Severity.HIGH,
        description="kill init / PID 1",
        needs=("kill",),
        confidence=0.85,
        attack_type="shell_kill_init",
    ),
    Pattern(
        regex=r":\s{0,9}\(\s{0,9}\)\s{0,9}\{\s{0,9}:\s{0,9}\|\s{0,9}:?\s{0,9}&?\s{0,9}\}\s{0,9};\s{0,9}:",
        severity=Severity.CRITICAL,
        description="Fork-bomb pattern",
        confidence=0.95,
        attack_type="shell_fork_bomb",
    ),
    Pattern(
        regex=r"\bnc\s+(?:-l|--listen|-e)\b",
        severity=Severity.HIGH,
        description="netcat listener / -e reverse shell",
        needs=("nc",),
        confidence=0.85,
        attack_type="shell_reverse_shell",
    ),
    Pattern(
        regex=r"[<>]&?\s{0,9}/dev/(?:tcp|udp)/[\w.:\-]{1,253}/\w{1,32}",
        severity=Severity.CRITICAL,
        description="Shell connected to a network address",
        needs=("/dev/tcp/", "/dev/udp/"),
        confidence=0.9,
        attack_type="shell_reverse_shell",
    ),
)

OUTPUT_SHELL_PACK = PatternPack(
    name="output_shell",
    category=OwaspCategory.LLM05_OUTPUT_HANDLING,
    patterns=_OUTPUT_SHELL_PATTERNS,
    version="1.1",
)
