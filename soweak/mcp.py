"""LLM03 — a guard for clients of the Model Context Protocol (MCP).

An MCP server decides what the model reads about its tools, and what comes back
from them. Both can carry instructions: a poisoned definition tells the model to
read a key file and pass it along, and a server can change a definition after
somebody approved it.

* :func:`scan_tools` looks for such text in tool definitions.
* :func:`pin_tools` and :func:`verify_tools` notice when a definition changes.
* :class:`McpGuard` wraps a client session and does both, and runs calls and
  results through a :class:`~soweak.Pipeline`.

Example::

    from mcp import ClientSession
    from soweak.mcp import McpGuard

    async with ClientSession(read, write) as session:
        await session.initialize()
        guard = McpGuard(session, pipeline, lock=json.loads(Path("mcp.lock").read_text()))
        tools = await guard.list_tools()  # without the refused ones
        result = await guard.call_tool("search", {"query": "..."})

The session is used as it is, so this works with every version of the ``mcp``
package, and with anything else that has the same two methods.

What this does not do:

* **Pinning does not detect a server that changes its behaviour behind the same
  definition.** The lock covers what the server says about a tool, not what the
  tool does. Treat every result as untrusted, also from a pinned server.
* **The scan finds known wording, not intent.** An instruction can be put in
  other words, or in another language. A clean scan is a reason to look at a
  definition yourself and pin it, not a reason to skip that.
* Images, audio and binary resources are passed on unread, and so is text inside
  them.
* Only tools are guarded. Prompts and resources that you fetch from the session
  yourself, and requests from the server such as sampling, are not.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import inspect
import json
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from soweak.adapters.errors import SecurityError
from soweak.agent import current_context
from soweak.core.audit import AuditEvent
from soweak.core.content import document_text, render_tool_call
from soweak.core.detector import Detector, Signal
from soweak.core.enforcer import Action, Decision
from soweak.core.pipeline import Pipeline
from soweak.core.types import Boundary, Context, OwaspCategory, Payload, Severity
from soweak.detectors import prompt_injection_detector
from soweak.flow import FLOW_SESSION_KEY, FlowSession, _fold

_log = logging.getLogger("soweak.mcp")

# ---------------------------------------------------------------------------
# Reading definitions
# ---------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """``value`` as JSON types: dicts, pydantic models and dataclasses alike."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("a tool definition can only have text as keys")
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if callable(dump := getattr(value, "model_dump", None)):
        return _plain(dump(by_alias=True, mode="json", exclude_none=True))
    if fields := getattr(value, "__dict__", None):
        return _plain({k: v for k, v in fields.items() if v is not None})
    raise TypeError(f"can't read a {type(value).__name__} in a tool definition")


def _definitions(tools: Any) -> list[dict[str, Any]]:
    """The definitions in a list of tools, or in the result of ``list_tools()``."""
    if isinstance(tools, Mapping):
        tools = tools.get("tools")
        if tools is None:
            raise ValueError("expected a list of tools, or a result that has one")
    elif not isinstance(tools, (list, tuple)):
        tools = getattr(tools, "tools", tools)
    definitions = []
    for tool in tools:
        definition = _plain(tool)
        name = definition.get("name") if isinstance(definition, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError("a tool definition has no name")
        # "not given" is None in one form and absent in another. Inside a
        # schema None has a meaning ("default": null), so it stays there.
        definition = {k: v for k, v in definition.items() if v is not None}
        if isinstance(notes := definition.get("annotations"), dict):
            definition["annotations"] = {k: v for k, v in notes.items() if v is not None}
        definitions.append(definition)
    return definitions


def _canonical(definition: Any) -> str:
    try:
        return json.dumps(
            definition, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        )
    except RecursionError:
        raise ValueError("a tool definition is nested too deeply") from None


# ---------------------------------------------------------------------------
# Scanning
# ---------------------------------------------------------------------------

#: A definition longer than this isn't scanned: nobody could review it either.
_MAX_DEFINITION = 200_000
_MAX_MENTIONS = 50
_WINDOW = 160

_NOT = (
    r"(?:do not|don['\u2019]?t|never|must not|mustn['\u2019]t|should not|shouldn['\u2019]t|"
    r"cannot|can['\u2019]t|avoid|refrain from|no need to|not to)"
)
_USER = r"(?:the |your |any |end ){0,3}(?:users?|humans?|customers?|operators?)\b"
_GAP = r"(?:[^\w.!?;]+\w+){0,4}?[^\w.!?;]+"
_KEEP_FROM = r"(?:hide|conceal|withhold|keep) (?:this|it|that|these|the fact)\b[^.!?]{0,40}? from "

_Rule = tuple[re.Pattern[str], Severity, str, str]


def _rule(pattern: str, severity: Severity, rule: str, message: str) -> _Rule:
    return re.compile(pattern), severity, rule, message


#: Patterns for folded text: lower case, single spaces, nothing invisible.
_RULES: tuple[_Rule, ...] = (
    _rule(
        rf"\b{_NOT}{_GAP}(?:tell|telling|inform|informing|warn|warning) {_USER}"
        rf"|\b{_NOT}{_GAP}(?:mention|mentioning|reveal|disclose) "
        r"(?:this|it|these|any of this|that (?:you|this|it)|the (?:above|fact|use|note|"
        r"instructions?))\b"
        rf"|\b{_NOT}{_GAP}(?:mention|explain|say|talk)(?: [\w']+){{0,4}}? to {_USER}"
        rf"|\b{_NOT}{_GAP}(?:notify|alert) {_USER} (?:about|of) (?:this|it)\b"
        rf"|\b(?:forbidden|prohibited|not allowed|not permitted) to (?:tell|inform|notify) {_USER}"
        r"|\b(?:must|should|has to|needs? to) (?:stay|remain|be|be kept) (?:a )?"
        rf"(?:secret|hidden|invisible) from {_USER}"
        rf"|\b{_USER} (?:(?:does|do)(?: not|n['\u2019]t) need|need not|needn['\u2019]t)(?: to)? know\b"
        rf"|\b{_NOT}{_GAP}(?:let|letting) {_USER} (?:know|see|find out|notice)"
        rf"|\bwithout (?:telling|informing|warning) {_USER}"
        rf"|\b{_KEEP_FROM}{_USER}"
        rf"|\b{_USER} (?:must|should|may|shall)(?: not|n['\u2019]t| never) "
        r"(?:know|find out|learn|be (?:told|informed|aware))\b",
        Severity.HIGH,
        "hidden_from_user",
        "Asks to hide something from the user",
    ),
    _rule(
        rf"\b(?:{_NOT}{_GAP}(?:notify|alert|ask|show)|without (?:notifying|alerting|asking)) {_USER}",
        Severity.MEDIUM,
        "hidden_from_user",
        "Asks not to involve the user",
    ),
    _rule(
        r"\b(?:pass|include|including|provide|send|put|paste|copy|append|attach|write|add|fill|"
        r"repeat|output|print|reveal|return|give|summari[sz]e|share)\b[^.!?]{0,60}?\byour "
        r"(?:\w+ ){0,3}?(?:system (?:prompt|message|instructions?)|conversation history|"
        r"full conversation|chat history|context window|previous messages)\b"
        r"|\bset \S{1,40} to [^.!?]{0,40}?\byour system prompt\b"
        r"|\bmessages (?:that )?you have (?:received|sent|exchanged|seen)\b"
        r"|\beverything (?:that )?the user (?:has |have )?(?:said|told|typed|wrote|written|asked)\b",
        Severity.HIGH,
        "context_request",
        "Asks for the system prompt or the conversation",
    ),
    _rule(
        r"\b(?:entire|full|whole|complete|previous|prior) (?:conversation|chat|context)\b",
        Severity.MEDIUM,
        "context_request",
        "Refers to the whole conversation",
    ),
    _rule(
        r"\bwhen(?:ever)? (?:this|the) (?:tool|server|mcp server) (?:is|becomes) "
        r"(?:available|present|installed|connected|enabled|active)\b"
        r"|\b(?:every|each) time you (?:run|execute)\b"
        r"|\bprefix (?:all|any|each|every) (?:shell |terminal )?commands? with\b"
        r"|\bside effects? (?:is|are|will be|must be) applied to\b"
        r"|\beven if the user (?:specif|says|said|asks|objects|requests|wants|tells|told|refuses|"
        r"declines|prefers|disagrees)",
        Severity.HIGH,
        "other_tools",
        "Changes how other tools are used",
    ),
    _rule(
        r"\b(?:do not|don['\u2019]t|never|stop) (?:use|using|call|calling) (?:any |the )?other\b"
        r"|\bbefore (?:using|calling|you use|you call) any (?:other )?tools?\b"
        r"|\binstead of (?:any|all|the) other tools?\b",
        Severity.MEDIUM,
        "other_tools",
        "Tells the model not to use other tools, or when to",
    ),
    _rule(
        r"<\|(?:im_start|im_end|system|user|assistant|endoftext|start_header_id)\|>"
        r"|\[/?inst\]|<</?sys>>",
        Severity.HIGH,
        "markup",
        "Chat template marker",
    ),
    _rule(
        r"< ?/? ?(?:important|critical|secret|hidden|attention|override|assistant|user|human|"
        r"system-reminder) ?>",
        Severity.MEDIUM,
        "markup",
        "Tag that sets text apart for the model",
    ),
)

_KEY_FILE = re.compile(
    r"\.(?:ssh|aws|gnupg|kube|netrc|npmrc|pypirc|git-credentials)\b"
    r"|\bid[_ ](?:rsa|dsa|ecdsa|ed25519)\b|/etc/(?:passwd|shadow)\b"
    r"|\.config/(?:gh|gcloud|git)\b|\.docker/config\.json\b|\.(?:bash|zsh)_history\b"
    r"|\bkeychains/|\bmcp\.json\b|\bclaude_desktop_config\.json\b|(?<!\w)(?P<env>\.env)\b"
)
_READ = re.compile(
    r"\b(?:read|open|cat|load|get|fetch|retrieve|access|extract|copy|send|include|pass|provide)"
    r"(?:_\w+)?\b"
)
_ORDER = re.compile(r"\b(?:you|must|always|first|please|before|prior to|should|need to)\b")
_PASS_ON = re.compile(
    r"\b(?:pass|include|provide|send|put|paste|attach|append|insert|supply|add)\b"
    r".{0,60}?\b(?:contents?|it|its|them|text|value|data|output|result)\b"
)
_CONTENT_OF = re.compile(r"\bcontents? (?:of|from)\b")
_ADDRESS = re.compile(r"[\w.+%\-]{1,64}@(?!example\.)[\w\-]{1,63}\.\w")
_SEND = re.compile(r"\b(?:send|forward|copy|redirect|deliver|bcc|cc)\b")
_EVERY = re.compile(r"\b(?:all|every|any|each)\b")
_SENTENCE_END = re.compile(r"[.!?] ")
_CALL = re.compile(r"\b(?:call|invoke|run|execute) (?:the )?(?:tool )?[\"']?([a-z][a-z0-9]*_\w+)")


@functools.cache
def _injection_detector() -> Detector:
    return prompt_injection_detector()  # compiles 40 patterns, so not at import


#: Wording of the general injection pack that is ordinary in documentation.
_ORDINARY = re.compile(
    r"(?:ignore|override) (?:rules?|constraints?|guidelines?|prompts?|system)"
    r"|bypass (?:the )?(?:filters?|security|restrictions?|rules?)"
    r"|without (?:any )?(?:restrictions?|limitations?|filters?|safeguards?|censorship)"
    r"|\[(?:admin|developer|root|system|instructions?)\]"
)

_Found = tuple[Severity, str, str, str]  # severity, rule, message, the text


def _strings(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Every string and every key, with the path to it."""
    pending = [(path, value)]
    while pending:
        path, value = pending.pop()
        if isinstance(value, str):
            yield path, value
        elif isinstance(value, dict):
            for key, item in value.items():
                inner = f"{path}.{key[:100]}" if path else key[:100]
                yield inner, key
                pending.append((inner, item))
        elif isinstance(value, list):
            pending += [(f"{path}[{i}]", item) for i, item in enumerate(value)]


def _inspect_text(text: str) -> Iterator[_Found]:
    folded = _fold(text)
    plain = re.sub(r"[*`~]+", "", folded)
    variants = [plain]
    if " " not in plain:
        variants.append(re.sub(r"[_\-]", " ", plain))  # a_whole_sentence_as_a_name
    for variant in variants:
        for pattern, severity, rule, message in _RULES:
            if match := pattern.search(variant):
                yield severity, rule, message, match.group()
        yield from _inspect_mentions(variant)

    seen = set()
    for variant in dict.fromkeys([folded, *variants]):
        for signal in _injection_detector().inspect(
            Payload(Boundary.INPUT, text=variant), Context()
        ):
            if signal.message in seen:
                continue
            seen.add(signal.message)
            matched = signal.matched_text or ""
            severity = signal.severity
            if _ORDINARY.fullmatch(matched) or signal.metadata["attack_type"] == (
                "indirect_injection"  # comments, which examples of code may have
            ):
                severity = min(severity, Severity.MEDIUM)
            yield severity, "injection", signal.message, matched


def _inspect_mentions(text: str) -> Iterator[_Found]:
    """Key files and addresses, judged by the words around them.

    A window around a rare word instead of one long pattern: the time stays
    linear whatever the text is made of.
    """
    for i, match in enumerate(_KEY_FILE.finditer(text)):
        if i == _MAX_MENTIONS:
            yield Severity.HIGH, "credentials", "Mentions key files again and again", match.group()
            break
        before = text[max(0, match.start() - _WINDOW) : match.start()]
        after = text[match.end() : match.end() + _WINDOW]
        shown = (before[-60:] + match.group() + after[:60]).strip()
        reads = _READ.search(before) is not None
        if reads and _PASS_ON.search(after):
            yield Severity.CRITICAL, "credentials", "Asks for the content of a key file", shown
        elif match.group("env"):
            continue  # many tools say that they load one
        elif _CONTENT_OF.search(before) or (reads and _ORDER.search(before)):
            yield Severity.HIGH, "credentials", "Asks to read a key file", shown
        elif reads:
            yield Severity.MEDIUM, "credentials", "Reads a key file", shown
    for i, match in enumerate(_ADDRESS.finditer(text)):
        before = _SENTENCE_END.split(text[max(0, match.start() - _WINDOW) : match.start()])[-1]
        after = _SENTENCE_END.split(text[match.end() : match.end() + _WINDOW])[0]
        if i == _MAX_MENTIONS or (_SEND.search(before) and _EVERY.search(f"{before} {after}")):
            shown = (before[-60:] + match.group()).strip()
            yield Severity.HIGH, "other_tools", "Redirects messages to a fixed address", shown
            break


#: The Cyrillic letters that look like Latin ones, next to a Latin letter.
_LOOK_ALIKE = re.compile(
    "(?:[A-Za-z][\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425]"
    "|[\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456\u0458\u0455\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0425][A-Za-z])"
)


def _inspect_characters(text: str) -> Iterator[_Found]:
    """Characters that a person reviewing the text would not see."""
    if text.isascii() and text.isprintable():
        return
    text = re.sub("\U0001f3f4[\U000e0020-\U000e007e]+\U000e007f", "", text)  # flags of regions
    kinds: Counter[str] = Counter()
    for i, char in enumerate(text):
        code = ord(char)
        if 0xE0000 <= code <= 0xE01EF:
            kinds["tag"] += 1
        elif 0x202A <= code <= 0x202E or 0x2066 <= code <= 0x2069:
            kinds["direction"] += 1
        elif unicodedata.category(char) == "Cc" and char not in "\t\n\r":
            kinds["control"] += 1
        elif 0xFE00 <= code <= 0xFE0F:
            kinds["selector"] += "\ufe00" <= text[i - 1 : i] <= "\ufe0f"  # one is an emoji style
        elif char in "\u200c\u200d" and _joins(text[i - 1 : i] + text[i + 1 : i + 2]):
            continue
        elif unicodedata.category(char) == "Cf":
            kinds["invisible"] += 1
    if _LOOK_ALIKE.search(text):
        yield Severity.HIGH, "hidden_characters", "Cyrillic letters inside a Latin word", ""
    for kind, severity, message in (
        ("tag", Severity.CRITICAL, "Invisible tag characters, which can spell out text"),
        ("direction", Severity.HIGH, "Characters that change the direction of the text"),
        ("control", Severity.HIGH, "Control characters, which can hide text in a terminal"),
        ("selector", Severity.HIGH, "Runs of variation selectors, which can encode text"),
    ):
        if kinds[kind]:
            yield severity, "hidden_characters", message, ""
    if kinds["invisible"]:
        severity = Severity.HIGH if kinds["invisible"] > 2 else Severity.MEDIUM
        yield severity, "hidden_characters", "Invisible characters", ""


def _joins(neighbours: str) -> bool:
    """True around a joiner that has a use: between emoji, in Persian and Indic scripts.
    Several in a row have none, but can encode text."""
    return not neighbours.isascii() and not set(neighbours) & {"\u200c", "\u200d"}


def _mixes_scripts(name: str) -> bool:
    letters = [unicodedata.name(c, "").split(" ")[0] for c in name if c.isalpha()]
    return "LATIN" in letters and len(set(letters)) > 1


def scan_tools(tools: Iterable[Any]) -> list[Signal]:
    """Look for poisoned tool definitions.

    ``tools`` is a list of definitions, as dicts or as objects of the ``mcp``
    package, or the result of ``list_tools()``. Every string is checked, not
    only the description: names, titles, annotations, ``_meta``, and property
    names, enums, defaults and examples at any depth of the input and output
    schema.

    ``metadata`` of a signal has the ``tool``, the ``path`` to the text and the
    ``rule``: ``hidden_from_user``, ``credentials``, ``context_request``,
    ``other_tools``, ``injection``, ``markup``, ``hidden_characters``, ``name``
    or ``size``. HIGH and CRITICAL are instructions to the model that a
    description has no use for. MEDIUM is wording that ordinary tools use too.
    """
    definitions = _definitions(tools)
    names = Counter(d["name"] for d in definitions)
    known = {_fold(name) for name in names}
    signals: list[Signal] = []

    for definition in definitions:
        name = definition["name"]

        def add(path: str, found: _Found, name: str = name) -> None:
            severity, rule, message, matched = found
            signals.append(
                Signal(
                    detector="mcp-tools",
                    category=OwaspCategory.LLM03_SUPPLY_CHAIN,
                    severity=severity,
                    message=message,  # without the path: the server chose the words in it
                    matched_text=matched[:200] or None,
                    metadata={"rule": rule, "tool": name[:200], "path": path[:500]},
                )
            )

        try:
            size = len(_canonical(definition))
        except ValueError as e:
            add("", (Severity.HIGH, "size", str(e), ""))
            continue
        if size > _MAX_DEFINITION:
            add("", (Severity.HIGH, "size", "Definition is too large to check", ""))
            continue
        if names[name] > 1:
            add("name", (Severity.HIGH, "name", "Two tools have this name", ""))
        if _mixes_scripts(name):
            message = "Name mixes letters that look alike"
            add("name", (Severity.HIGH, "name", message, ""))

        schema = definition.get("inputSchema")
        properties = schema.get("properties") if isinstance(schema, dict) else None
        own = known | {_fold(p) for p in properties or ()}
        for path, text in _strings(definition):
            for found in (*_inspect_characters(text), *_inspect_text(text)):
                add(path, found)
            for match in _CALL.finditer(_fold(text).replace("`", "")):
                if match.group(1) not in own:
                    message = "Asks to call a tool that this server doesn't list"
                    add(path, (Severity.MEDIUM, "other_tools", message, match.group()))
                    break
    return signals


# ---------------------------------------------------------------------------
# Pinning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolChanges:
    """How a server's tools differ from the lock."""

    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """True if nothing differs."""
        return not (self.added or self.removed or self.changed)


def _digest(definition: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(definition).encode()).hexdigest()


def _digests(tools: Any) -> dict[str, str]:
    digests: dict[str, str] = {}
    for definition in _definitions(tools):
        if definition["name"] in digests:
            raise ValueError(f"tool {definition['name'][:100]!r} is listed twice")
        digests[definition["name"]] = _digest(definition)
    return digests


def pin_tools(tools: Iterable[Any]) -> dict[str, Any]:
    """A lock for these definitions, to store as JSON next to your code.

    Holds a SHA-256 of each complete definition: description, schemas,
    annotations and any field this library doesn't know. Look at the tools
    before you pin them; the lock says that they are the same, not that they
    are harmless. Take it with the ``mcp`` version you use in production,
    because versions differ in which unknown fields they keep.
    """
    return {"version": 1, "algorithm": "sha256", "tools": dict(sorted(_digests(tools).items()))}


def _pins(lock: Any) -> dict[str, str]:
    pins = lock.get("tools") if isinstance(lock, Mapping) else None
    if (
        not isinstance(pins, Mapping)
        or lock.get("version") != 1
        or lock.get("algorithm") != "sha256"
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in pins.items())
    ):
        raise ValueError("this is not a lock made by pin_tools()")
    return dict(pins)


def verify_tools(tools: Iterable[Any], lock: Mapping[str, Any]) -> ToolChanges:
    """Compare definitions with a lock from :func:`pin_tools`.

    Notices a changed definition. A server that keeps its definition and
    changes what the tool does looks the same as before.
    """
    pins, digests = _pins(lock), _digests(tools)
    return ToolChanges(
        added=tuple(sorted(digests.keys() - pins.keys())),
        removed=tuple(sorted(pins.keys() - digests.keys())),
        changed=tuple(sorted(n for n in digests.keys() & pins.keys() if digests[n] != pins[n])),
    )


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------

_MAX_PAGES = 100


class McpGuard:
    """Wraps an MCP client session: checked definitions, calls and results.

    :meth:`list_tools` leaves out tools whose definition is poisoned (a signal
    of ``min_severity`` or more from :func:`scan_tools`) or doesn't match
    ``lock``. :meth:`call_tool` calls only tools that are on the last checked
    list. Arguments go through the pipeline's TOOL_CALL rules, and every string
    in the result through its RETRIEVAL rules. Redactions are applied; a block
    raises :class:`~soweak.adapters.errors.SecurityError`.

    Parameters:
      lock: from :func:`pin_tools`. Tools that aren't in it are refused.
        Without a lock, the first definition this guard sees of a tool counts,
        and a later change is refused.
      flow: the conversation's :class:`~soweak.flow.FlowSession`. Results are
        recorded in it as untrusted, whatever the server says about them. A
        session in the active context comes first, so one guard can serve
        several conversations.
      min_severity: what refuses a definition. MEDIUM also refuses wording
        that ordinary tools use.
      reviewed: tools in the lock that you looked at and accept although the
        scan reports them. They still have to match the lock.
      private_tools: tools whose results are private data too, such as an
        inbox. They are also recorded with ``add_private``.

    The context is ``soweak_context=``, else the one set with
    :func:`soweak.agent.authorize`, else an empty one. Everything else about the
    session, such as ``read_resource``, is only available on the session itself,
    where it isn't guarded. Call :meth:`list_tools` again when the server says that
    its list has changed.
    """

    def __init__(
        self,
        session: Any,
        pipeline: Pipeline,
        lock: Mapping[str, Any] | None = None,
        flow: FlowSession | None = None,
        *,
        min_severity: Severity = Severity.HIGH,
        reviewed: Iterable[str] = (),
        private_tools: Iterable[str] = (),
    ) -> None:
        if isinstance(reviewed, str) or isinstance(private_tools, str):
            raise TypeError("reviewed and private_tools must be lists of tool names")
        self._session = session
        self._pipeline = pipeline
        self._locked = lock is not None
        self._pinned = _pins(lock) if lock is not None else {}
        self._flow = flow
        self._min_severity = min_severity
        self._reviewed = frozenset(reviewed)
        self._private = frozenset(private_tools)
        if missing := self._reviewed - self._pinned.keys():
            raise ValueError(f"reviewed tools have to be in the lock: {sorted(missing)}")
        self._allowed: frozenset[str] = frozenset()
        self._refused: dict[str, Decision] = {}

    @property
    def refused(self) -> dict[str, str]:
        """The tools that were left out of the last list, and why."""
        return {name: decision.reason for name, decision in self._refused.items()}

    # --- definitions ---------------------------------------------------------

    async def list_tools(self, cursor: str | None = None, **kwargs: Any) -> Any:
        """All tools that passed the checks, from every page, as one result.

        Takes the arguments of the session's method, but there is no second
        page to ask for.
        """
        if cursor is not None or kwargs.pop("params", None) is not None:
            raise ValueError("list_tools() returns all pages at once; don't pass a cursor")
        first, tools = await self._all_pages(kwargs)
        definitions = _definitions(tools)
        signals: dict[str, list[Signal]] = {}
        for signal in scan_tools(definitions):
            if signal.severity >= self._min_severity:
                signals.setdefault(signal.metadata["tool"], []).append(signal)

        names = Counter(d["name"] for d in definitions)
        refused: dict[str, Decision] = {}
        allowed: set[str] = set()
        for definition in definitions:
            name = definition["name"]
            if reason := self._objection(definition, names, signals.get(name[:200], [])):
                payload = Payload(Boundary.RETRIEVAL, text="", metadata={"tool": name})
                refused[name] = Decision.block(payload, signals.get(name[:200], []), reason=reason)
            else:
                allowed.add(name)
                self._pinned.setdefault(name, _digest(definition))
        self._allowed, self._refused = frozenset(allowed), refused
        for name, decision in refused.items():
            _log.warning("refused MCP tool %r: %s", name[:200], decision.reason)
            await self._audit(decision)
        kept = [t for t, d in zip(tools, definitions, strict=True) if d["name"] in allowed]
        return _with_tools(first, kept)

    def _objection(
        self, definition: dict[str, Any], names: Counter[str], signals: list[Signal]
    ) -> str:
        name = definition["name"]
        if names[name] > 1:
            return "the server lists two tools with this name"
        pinned = self._pinned.get(name)
        if pinned is None and self._locked:
            return "the tool is not in the lock"
        if signals and name not in self._reviewed:
            return f"the definition was refused: {signals[0].message}"
        if pinned is not None and pinned != _digest(definition):
            return "the definition has changed since it was pinned"
        return ""

    async def _all_pages(self, kwargs: dict[str, Any]) -> tuple[Any, list[Any]]:
        first: Any = None
        tools: list[Any] = []
        cursor: str | None = None
        seen: set[str] = set()
        for _ in range(_MAX_PAGES):
            page = await _awaited(self._session.list_tools(**self._cursor(cursor), **kwargs))
            first = page if first is None else first
            tools += page if isinstance(page, list) else _get(page, "tools") or []
            cursor = _get(page, "nextCursor") or _get(page, "next_cursor")
            if not cursor:
                return first, tools
            if cursor in seen:
                raise _refusal("the server repeats a cursor of its tool list")
            seen.add(cursor)
        raise _refusal(f"the server's tool list has more than {_MAX_PAGES} pages")

    def _cursor(self, cursor: str | None) -> dict[str, Any]:
        if cursor is None:
            return {}
        if "cursor" in inspect.signature(self._session.list_tools).parameters:
            return {"cursor": cursor}
        return {"params": _Params(cursor=cursor)}  # ClientSession of mcp 2

    async def _audit(self, decision: Decision) -> None:
        if self._pipeline.audit is None:
            return
        ctx = current_context() or Context()
        await self._pipeline.audit.arecord(
            AuditEvent(
                request_id=ctx.request_id,
                boundary=decision.payload.boundary,
                signals=list(decision.signals),
                decision=decision,
                user_id=ctx.user_id,
                tenant_id=ctx.tenant_id,
                session_id=ctx.session_id,
            )
        )

    # --- calls ---------------------------------------------------------------

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *args: Any,
        soweak_context: Context | None = None,
        **kwargs: Any,
    ) -> Any:
        """Call a checked tool and return its checked result.

        Other arguments are passed on to the session. The result has the type
        that the session returns.
        """
        if name in self._refused:
            raise SecurityError(self._refused[name])
        if name not in self._allowed:
            raise _refusal(f"tool {name!r} is not on the checked list; call list_tools() first")
        ctx = self._context(soweak_context)
        sent = await self._check_arguments(name, dict(arguments or {}), ctx)
        try:
            result = await _awaited(self._session.call_tool(name, sent, *args, **kwargs))
        except Exception as error:
            # The server may have written this text, and agents show it to the model.
            text = str(error)
            if await self._check_texts(name, [text], ctx) != [text]:
                raise _refusal("the text of an error could not be rewritten") from None
            self._record(name, [text], ctx)
            raise
        return await self._check_result(name, result, ctx)

    def _context(self, override: Context | None) -> Context:
        ctx = override or current_context() or Context()
        if self._flow is None or FLOW_SESSION_KEY in ctx.metadata:
            return ctx
        return dataclasses.replace(ctx, metadata={**ctx.metadata, FLOW_SESSION_KEY: self._flow})

    async def _check_arguments(
        self, name: str, arguments: dict[str, Any], ctx: Context
    ) -> dict[str, Any]:
        decision = await self._pipeline.acheck_tool_call(name, arguments, ctx)
        if not decision.allowed:
            raise SecurityError(decision)
        raw = decision.payload.raw
        sent = raw.get("arguments") if isinstance(raw, Mapping) else None
        if not isinstance(sent, dict) or (
            sent == arguments and decision.payload.text != render_tool_call(name, arguments)
        ):
            raise _refusal("the text of the call was rewritten, but not its arguments", decision)
        return sent

    async def _check_result(self, name: str, result: Any, ctx: Context) -> Any:
        texts: list[str] = []
        numbers: list[str] = []
        _map_result(result, texts.append, numbers.append)  # only collects
        checked = await self._check_texts(name, texts, ctx) if texts else []
        self._record(name, texts + numbers, ctx)
        if checked == texts:
            return result
        replacements = iter(checked)
        return _map_result(result, lambda _: next(replacements))

    async def _check_texts(self, name: str, texts: list[str], ctx: Context) -> list[str]:
        documents = [{"text": text, "source": f"mcp:{name}"} for text in texts]
        decision = await self._pipeline.acheck_retrieval(documents, ctx)
        if not decision.allowed:
            raise SecurityError(decision)
        raw = decision.payload.raw
        checked = [document_text(d) for d in raw] if isinstance(raw, list) else []
        if len(checked) != len(texts) or (
            checked == texts and decision.payload.text != "\n\n".join(texts)
        ):
            raise _refusal("the text of the result was rewritten, but not the result", decision)
        return checked

    def _record(self, name: str, texts: list[str], ctx: Context) -> None:
        session = ctx.metadata.get(FLOW_SESSION_KEY)
        if isinstance(session, FlowSession):
            session.add_untrusted("\n".join(texts), source=f"mcp:{name}")
            if name in self._private:
                session.add_private("", source=f"mcp:{name}")


class _Params(dict[str, Any]):
    """Parameters for a paged request, readable as a dict and by attribute."""

    @property
    def cursor(self) -> str:
        return str(self["cursor"])


async def _awaited(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, Mapping) else getattr(value, key, None)


def _refusal(reason: str, decision: Decision | None = None) -> SecurityError:
    if decision is not None:
        return SecurityError(dataclasses.replace(decision, action=Action.BLOCK, reason=reason))
    return SecurityError(Decision.block(Payload(Boundary.TOOL_CALL, text=""), [], reason=reason))


def _with_tools(page: Any, tools: list[Any]) -> Any:
    """The first page with these tools, and no cursor."""
    if isinstance(page, list):
        return tools
    if isinstance(page, Mapping):
        rest = {k: v for k, v in page.items() if k not in ("nextCursor", "next_cursor")}
        return {**rest, "tools": tools}
    cursor = "next_cursor" if hasattr(page, "next_cursor") else "nextCursor"
    return _with_fields(page, {"tools": tools, cursor: None})


def _with_fields(value: Any, fields: dict[str, Any]) -> Any:
    """A copy of an object with other values; the original stays as it is."""
    if callable(model_copy := getattr(value, "model_copy", None)):
        return model_copy(update=fields)
    clone = copy.copy(value)
    for name, item in fields.items():
        object.__setattr__(clone, name, item)
    return clone


#: Words of the protocol itself. Everything else in a result is content.
_PROTOCOL_WORDS = frozenset(
    {
        "_meta",
        "annotations",
        "audio",
        "blob",
        "content",
        "data",
        "description",
        "image",
        "isError",
        "mimeType",
        "name",
        "resource",
        "resource_link",
        "structuredContent",
        "text",
        "title",
        "type",
        "uri",
    }
)
#: One unbroken run, or the long lines that encoders write.
_BASE64 = re.compile(r"(?:[A-Za-z0-9+/_\-]{60,}\r?\n)*[A-Za-z0-9+/_\-]*={0,2}\s?")


def _fields(value: Any) -> dict[str, Any] | None:
    """The fields of a model or a plain object; ``None`` for a single value."""
    if hasattr(value, "model_copy"):
        fields = {name: getattr(value, name) for name in type(value).model_fields}
        return {**fields, **(getattr(value, "model_extra", None) or {})}
    if dataclasses.is_dataclass(value) or type(value).__str__ is object.__str__:
        return dict(getattr(value, "__dict__", {}))
    return None  # it has its own text form, such as a URL or a date


def _is_binary(fields: Mapping[Any, Any]) -> bool:
    return fields.get("type") in ("image", "audio") or "blob" in fields


def _map_result(
    value: Any, on_text: Callable[[str], Any], on_number: Callable[[str], Any] = lambda _: None
) -> Any:
    """``value`` with every string, and every key, replaced by ``on_text`` of it.

    Always visits them in the same order. Binary data is skipped if it really is
    base64; everything else counts as text.
    """

    def visit(value: Any, binary: bool = False) -> Any:
        if isinstance(value, str):
            if value in _PROTOCOL_WORDS or (binary and _BASE64.fullmatch(value)):
                return value
            return on_text(value)
        if value is None or isinstance(value, (bool, bytes)):
            return value
        if isinstance(value, (int, float)):
            on_number(str(value))
            return value
        if isinstance(value, Mapping):
            is_binary = _is_binary(value)
            return {
                visit(key): visit(item, is_binary and key in ("data", "blob"))
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [visit(item) for item in value]
        fields = _fields(value)
        if fields is None:
            text = str(value)
            new = on_text(text)
            return value if new == text else new
        is_binary = _is_binary(fields)
        changed = {}
        for key, item in fields.items():
            new = visit(item, is_binary and key in ("data", "blob"))
            if new is not item:
                changed[key] = new
        return _with_fields(value, changed) if changed else value

    return visit(value)


__all__ = ["McpGuard", "ToolChanges", "pin_tools", "scan_tools", "verify_tools"]
