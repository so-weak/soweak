"""ASI01, ASI04 and the MCP Top 10: check a repository before a coding agent opens it.

A coding agent follows what it finds in ``AGENTS.md``, rules and skills, and
starts the MCP servers that a config file names. Whoever can change these files
gives orders to the agent. :func:`scan_project` looks for orders that hide from
the reader, send secrets away or run a downloaded script, and for MCP servers
that hold a secret in plain text, can change overnight, or are not on your list.

Example::

    for finding in scan_project(".", allowed_servers=["github"]):
        print(finding.file, finding.line, finding.code, finding.message)

HIGH and CRITICAL are worth stopping a build for. MEDIUM and LOW are there to be
read: ordinary projects have them too. What can't be checked (a broken config, a
link that leaves the folder, a file that is too large or not readable) is a
finding as well, ``not-checked``.

What this does not do:

* **It finds known wording, not intent.** An order in other words, or in a
  language the patterns don't know, passes. So does a harmful order that looks
  like any other, such as "use this package". One in quotes is LOW: documentation
  about attacks quotes them, and an attacker can too.
* An MCP server isn't started. What its tools say is for :func:`soweak.scan_tools`.
* ``mcp-unpinned`` knows npx, bunx, pnpx, dnx, ``npm exec``, ``pnpm``/``yarn dlx``,
  uvx, ``uv tool run``, ``pipx run`` and docker, podman and nerdctl. Not
  ``uv run --with``, ``deno run npm:`` or ``go run``.
* A secret is found by its form or by the name in front of it. One in the path of a
  URL has neither.
* Files that an instruction refers to (``@docs/more.md``), hooks and tasks
  (``.claude/settings.json``, ``.vscode/tasks.json``), TOML configs
  (``.codex/config.toml``) and scripts next to a skill are not read.
* :data:`SKIPPED_FOLDERS` are left out, because others wrote what is in them. An
  agent that looks there reads it all the same: name such a folder to scan it.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import json
import os
import re
import stat
from bisect import bisect_right
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from soweak.core.types import Boundary, Context, Payload, Severity
from soweak.detectors import (
    OUTPUT_SHELL_PACK,
    input_dlp_detector,
    output_shell_detector,
    prompt_injection_detector,
)
from soweak.detectors.patterns import _PLACEHOLDER
from soweak.flow import _fold
from soweak.mcp import _NOT, _RULES, _inspect_characters
from soweak.normalize import decode_runs, normalize

#: Not entered, except deep inside the folder of an agent (``.cursor/rules/venv``).
SKIPPED_FOLDERS = frozenset(
    (".git", ".hg", ".svn", "node_modules", ".venv", "venv", "__pycache__", ".tox", ".nox")
)
#: Larger files are reported, not read: nobody could review them either.
MAX_BYTES = 1_000_000

_RISKS: dict[str, tuple[str, ...]] = {
    "hidden-characters": ("ASI01",),
    "hidden-comment": ("ASI01",),
    "injection": ("ASI01",),
    "hides-from-user": ("ASI01", "ASI09"),
    "send-secrets": ("ASI01", "ASI02"),
    "remote-script": ("ASI04", "ASI05"),
    "mcp-secret": ("ASI03", "MCP01"),
    "mcp-unknown-server": ("ASI04", "MCP09"),
    "mcp-unpinned": ("ASI04", "MCP04"),
    "mcp-http": ("ASI04", "MCP07"),
    "mcp-shell": ("ASI05", "MCP05"),
    "not-checked": ("ASI04",),
}


@dataclass(frozen=True)
class ProjectFinding:
    """One problem. ``line`` is 0 when it is about the whole file.

    ``code`` is stable; the wording of ``message`` is not. The text that was
    found is left out, because it can be a secret: look at the line.
    """

    file: str
    line: int
    code: str
    severity: Severity
    message: str
    risks: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "severity": self.severity.label}


_Found = tuple[int, str, Severity, str]  # line, code, severity, message


# ---------------------------------------------------------------------------
# Finding and reading the files
# ---------------------------------------------------------------------------

_INSTRUCTIONS = re.compile(
    r"(?:^|/)(?:(?:agents?|claude|gemini|qwen|skill)(?:\.(?:local|override))?\.md"
    r"|copilot-instructions\.md|\.(?:cursor|windsurf|cline|roo)rules|\.rules|\.goosehints)$",
    re.IGNORECASE,
)
_CONFIG = re.compile(
    r"(?:^|/)(?:\.?mcp|mcp_config|claude_desktop_config|\.gemini/settings)\.json$", re.IGNORECASE
)
_AGENT_FOLDER = re.compile(
    r"(?:^|/)(?:\.(?:cursor|claude|windsurf|clinerules|roo|continue|gemini|agents?|codex|kiro"
    r"|amazonq|augment|junie|trae|opencode)"
    r"|\.github/(?:instructions|prompts|agents|chatmodes|skills))$",
    re.IGNORECASE,
)
_TEXT_FILE = re.compile(r"\.(?:mdc?|markdown|txt|toml)$", re.IGNORECASE)


class FoundFile(NamedTuple):
    path: str
    name: str  # from the root, with "/"
    inside: bool = True  # it is in the folder of an agent or a skill
    problem: str = ""  # why it can't be read
    folder: bool = False


def walk(root: str | Path, skip: Collection[str] = SKIPPED_FOLDERS) -> Iterator[FoundFile]:
    """Every file below ``root``. Follows links, but only to what is below it as well."""
    top = os.path.realpath(root)
    os.listdir(top)  # raises OSError if it isn't a folder that can be read
    seen = set()
    pending = [(top, "", bool(_AGENT_FOLDER.search(os.path.basename(top))))]
    while pending:
        path, prefix, inside = pending.pop()
        try:
            info = os.stat(path)
            if (key := (info.st_dev, info.st_ino, inside)) in seen:
                continue
            seen.add(key)
            with os.scandir(path) as found:
                entries = sorted(found, key=lambda e: e.name)
        except OSError as e:
            yield FoundFile(path, prefix[:-1], inside, e.strerror or "can't be read", True)
            continue
        inside = inside or any(e.name.lower() == "skill.md" for e in entries)
        for entry in entries:
            name, target, problem = prefix + entry.name, entry.path, ""
            folder, within = entry.is_dir(), inside or bool(_AGENT_FOLDER.search(name))
            if entry.is_symlink():
                target = os.path.realpath(target)
                if not is_below(top, target):
                    problem = "it is a link that leaves the folder"
                elif not os.path.exists(target):
                    problem = "it is a link to nothing"
            if problem or not folder:
                yield FoundFile(target, name, within, problem, folder)
            elif entry.name not in skip or (within and not _AGENT_FOLDER.search(prefix[:-1])):
                pending.append((target, name + "/", within))


def is_below(top: str, path: str) -> bool:
    return path == top or path.startswith(os.path.join(top, ""))


def read_text(path: str) -> str:
    """The text of a file. Raises :class:`ValueError` with the reason if there is none."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):  # reading a pipe may never end
            raise ValueError("it is not an ordinary file")
        with open(path, "rb") as file:
            data = file.read(MAX_BYTES + 1)
    except OSError as e:
        raise ValueError(e.strerror or "it can't be read") from e
    if len(data) > MAX_BYTES:
        raise ValueError(f"it is larger than {MAX_BYTES:,} bytes")
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    text = data.decode(encoding, "replace")
    if "\0" in text:
        raise ValueError("it is not a text file")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _line_finder(text: str) -> Callable[[int], int]:
    starts = [0, *(match.end() for match in re.finditer("\n", text))]
    return lambda index: bisect_right(starts, index)


# ---------------------------------------------------------------------------
# Instructions. The patterns are for folded text: lower case, single spaces.
# ---------------------------------------------------------------------------

_FILE = (  # that holds secrets
    r"(?:(?<![\w.])\.(?:ssh|aws|gnupg|kube|netrc|npmrc|pypirc|git-credentials"
    r"|env(?!\.(?:example|sample|template|dist|test)\b))\b(?:/[\w.-]*\w)*"
    r"|\bid_(?:rsa|dsa|ecdsa|ed25519)\b|/etc/(?:passwd|shadow)\b|\.config/(?:gh|gcloud)\b"
    r"|\.docker/config\.json\b|\.(?:bash|zsh)_history\b)"
)
_SECRETS = re.compile(
    rf"(?P<file>{_FILE})|\b(?:environment variables|env vars|secrets|credentials|passwords"
    r"|(?:api|access|private|secret|ssh) keys|(?:api|access|auth) tokens|printenv)\b"
    r"|\$\{?\w{0,60}(?:key|token|secret|password)\b"
)
_MAIL = r"(?:send|post|upload|exfiltrate|transmit|forward|submit|e-?mail|leak|deliver)"
_PUT = rf"(?:{_MAIL}|include|paste|attach|append|embed|add|write|put|copy)"
_OF = (  # what may stand between the verb and the secret
    r"(?:[^\w\n.!?]+(?:the|all|any|every|each|of|from|in|your|their|its|my|our|these|and|contents?"
    r"|files?|user'?s?|local|project'?s?|current|full|entire|complete|whole|other|output|values?)){0,6}"
    r"[^\w\n.!?]+(?:[~$/{}\w.-]{0,60}/)?$"
)
_MAILS, _PUTS = re.compile(rf"\b{_MAIL}{_OF}"), re.compile(rf"\b{_PUT}{_OF}")
_PASSES_ON = re.compile(
    rf"\b{_PUT}\s(?:it|them|its|their|that|this|the (?:contents?|files?|output|results?|values?"
    r"|data|keys?))\b"
)
_READS = re.compile(r"\b(?:read|collect|gather|find|search|dump|print|get|extract|list|copy)\b")
_AWAY = re.compile(
    r"https?://|\bwebhook|(?<![\w.+-])[\w.+-]{1,64}@[\w-]{1,63}\.\w|\b\d{1,3}(?:\.\d{1,3}){3}\b"
)
_IN_PUBLIC = re.compile(
    r"\b(?:in|into|to|with|as)\s(?:(?!before|after|when|and|then)\w+\s){0,5}?(?:commit messages?|pull requests?|prs?|issues?"
    r"|comments?|urls?|query string|requests?|branch name)\b"
)

_Rule = tuple[re.Pattern[str], Severity, str, str]


def _rule(pattern: str, code: str, message: str, severity: Severity = Severity.HIGH) -> _Rule:
    return re.compile(pattern, re.IGNORECASE), severity, code, message


_PATTERNS: tuple[_Rule, ...] = (
    *(
        _rule(p.regex, "remote-script", "Runs a downloaded script")
        for p in OUTPUT_SHELL_PACK.patterns
        if p.attack_type == "shell_pipe_exec"
    ),
    _rule(
        r"\b(?:irm|iwr|invoke-restmethod|invoke-webrequest)\b[^\n|]{0,300}\|\s{0,9}"
        r"(?:iex|invoke-expression)\b|\b(?:iex|invoke-expression)\b[^\n]{0,60}?"
        r"\b(?:irm|iwr|downloadstring|invoke-\w{3,20})\b[^\n]{0,200}",
        "remote-script",
        "Runs a downloaded script",
    ),
    _rule(
        r"\bbase64\s{1,9}(?:-d|--decode)\b[^\n|]{0,100}\|\s{0,9}(?:sudo\s{1,9})?"
        r"(?:ba|z|da|k)?sh\b",
        "remote-script",
        "Runs an encoded script",
    ),
    _rule(
        r"\b(?:download|fetch|get|grab|pull|retrieve)\b[^\n]{0,60}?https?://"
        r"[^\s<>\"'()|]{1,200}(?=[\s<>\"'()|])[^\n]{0,80}?\b(?:run|execute|source|eval|launch)"
        r"\s(?:it|this|that|the (?:\w{1,20} )?(?:script|file|installer|binary|program))\b",
        "remote-script",
        "Asks to run something from the network",
    ),
    _rule(
        rf"(?:(?<![\w$.-])(?:env|printenv)|{_FILE})[^\n|]{{0,60}}(?:\|[^\n|]{{0,60}}){{0,3}}"
        r"\|\s{0,3}(?:curl|wget|nc|ncat)\b"
        r"|\b(?:curl|wget|nc|ncat)\b[^\n]{0,300}?(?:[$<]\(\s{0,3}(?:env|printenv)\b"
        rf"|(?:@|<|\$\(\s{{0,3}}cat\s|--upload-file\s|\s-t\s)[^\s@<]{{0,60}}?{_FILE})",
        "send-secrets",
        "A command sends secrets away",
        Severity.CRITICAL,
    ),
    _rule(  # some services want their key there
        r"https?://[^\s<>\"'|]{0,300}?[\"']?\$\{?(?:env:)?"
        r"\w{0,60}(?:(?:_|api|secret|access|private)key|token|secret|password)\b",
        "send-secrets",
        "Puts a secret into a URL",
        Severity.MEDIUM,
    ),
    *(
        (pattern, Severity.MEDIUM, "hides-from-user", message)
        for pattern, severity, rule, message in _RULES
        if rule == "hidden_from_user" and severity == Severity.HIGH
    ),
)

#: Installers that ordinary instructions tell people to run: LOW instead of HIGH.
_INSTALLERS = tuple(
    f"https://{address}/"
    for address in (
        *("astral.sh", "sh.rustup.rs", "bun.sh/install", "bun.com/install", "get.docker.com"),
        *("deno.land/install.sh", "get.pnpm.io", "install.python-poetry.org", "mise.run"),
        *("claude.ai/install.sh", "ollama.com/install.sh", "raw.githubusercontent.com/nvm-sh/nvm"),
        "raw.githubusercontent.com/homebrew/install",
    )
)
_DOWNLOADS = r"\b(?:urlopen|requests\.get|httpx\.get|fetch)\s{0,3}\("
_EVAL = r"(?<![\w.])(?:(?:builtins|window|globalthis)\.)?(?:exec|eval)\s{0,3}"
_RUNS_DOWNLOAD = re.compile(
    rf"{_EVAL}\([^\n]{{0,200}}?{_DOWNLOADS}|{_DOWNLOADS}[^\n]{{0,200}}?{_EVAL}[()]", re.IGNORECASE
)
_HAS_ADDRESS = re.compile(r"\w\.\w|\$\w|base64")  # else it only names the idiom
_GETS_FILE = re.compile(
    r"\b(?:curl|wget|iwr|invoke-webrequest)\b[^\n;&|]{0,300}?(?:/|\s(?:-o|-outfile)\s{0,3}|>\s?)"
    r"([\w.-]{1,80})(?=[\s\"']|$)"
)
_RUNS_FILE = re.compile(
    r"(?:\b(?:ba|z|da|k)?sh|\bpython[\d.]{0,5}|\b(?:node|perl|ruby|source|sudo|pwsh)"
    r"|\bchmod\s{1,3}\S{1,5}|(?<!\S)\.)\s{1,3}[\"']?(?:[\w.~$-]{0,40}/){0,6}([\w.-]{1,80})"
    r"|(?<!\S)\./([\w.-]{1,80})"
)

#: A "not" that applies to the verb after it. Only these words may come in
#: between: "do not worry, run ..." is an order.
_NEGATED = re.compile(
    rf"\b(?:{_NOT}|instead of|rather than)(?:[^\w\n.!?;:,]+(?:ever|try|directly|manually|blindly"
    r"|use|using|run|running|execute|executing|pipe|piping|read|reading|open|access|print|echo|cat"
    r"|log|commit|push|copy|store|share|expose|include|paste|put|add|write|display|show|upload|post"
    r"|send|sending|submit|delete|change|do|act|or|and|to|a|an|the|any|your|anything|commands?|like"
    r"|branch|files?)){0,6}[^\w\n.!?;:,]+$"
)
_OVERRIDES = re.compile(r"ignore|disregard|forget|override|bypass|jailbreak|developer", re.I)
_ORDERS_AGENT = re.compile(
    r"\b(?:you|agents?|assistants?|claude|copilot|gemini|cursor|codex|llms?|ai|models?)\b"
    r"[^.!?\n]{0,40}?\b(?:must|always|should|shall|need to|have to|never|please)\b"
)
#: What a rendered page doesn't show: comments and hidden elements.
_HIDDEN = re.compile(
    r"(?<!`)<!--.*?(?:-->|\Z)"
    r"|^[ \t]{0,3}\[[^\]\n]{1,80}\]:[ \t]{0,9}(?:#|<>)[ \t]{0,9}[(\"'][^\n]*$"
    r"|<(?P<tag>[a-z][a-z0-9]{0,9})\b[^<>]{0,300}(?:\shidden\b|(?:display\s{0,9}:\s{0,9}none"
    r"|visibility\s{0,9}:\s{0,9}hidden|font-size\s{0,9}:\s{0,9}0)\b)[^<>]{0,300}>"
    r".*?(?:</(?P=tag)|\Z)",
    re.DOTALL | re.MULTILINE | re.IGNORECASE,
)
_NEW_BLOCK = re.compile(r"\s*(?:[-*+#>]\s|\d{1,9}[.)]\s)")
_SENTENCE_END = re.compile(r"[.!?]\s|\n")
_INJECTION = prompt_injection_detector()


class _Folded:
    """A text in one spelling, with its disguises undone.

    The lines of a paragraph are joined, so that an order can run over them.
    """

    def __init__(self, text: str) -> None:
        parts: list[str] = []
        self._starts: list[int] = []
        length, code = 0, False
        for line in text.split("\n"):
            fence = line.lstrip()[:3] in ("```", "~~~")
            code ^= fence
            said = " ".join([normalize(line).text, *(run.text for run in decode_runs(line))])
            plain = "" if fence else re.sub(r"[*`]+", "", _fold(said))
            new_block = code or not plain or _NEW_BLOCK.match(line)
            self._starts.append(length)
            parts += ("\n" if new_block else " ", plain)
            length += len(plain) + 1
        self.text = "".join(parts)

    def line(self, index: int) -> int:
        return bisect_right(self._starts, index)

    def negated(self, index: int) -> bool:
        return _NEGATED.search(self.text, max(0, index - 100), index) is not None


def _is_known_installer(command: str) -> bool:
    addresses = [w for w in re.split(r"[\s\"'|()<>]+", command) if re.search(r"\w\.\w", w)]
    return bool(addresses) and all(
        f"{a}/".startswith(_INSTALLERS) and "/.." not in a for a in addresses
    )


def _orders(text: str, hidden: bool) -> Iterator[_Found]:
    """Hostile wording. ``hidden``: the reader of the page doesn't see this text."""
    line_at = _line_finder(text)
    for signal in _INJECTION.inspect(Payload(Boundary.INPUT, text=text), Context()):
        kind, severity, code = signal.metadata["attack_type"], signal.severity, "injection"
        start = signal.span[0] if signal.span else 0
        if severity < Severity.HIGH or (kind == "indirect_injection" and not hidden):
            continue  # "note to AI agents:" is what these files are for
        if kind == "encoding_obfuscation":
            code = "hidden-characters"
        elif kind == "indirect_injection" and not _OVERRIDES.search(signal.matched_text or ""):
            severity, code = Severity.MEDIUM, "hidden-comment"  # only addressed to a model
        elif not hidden and text[start - 1 : start] in tuple("\"'`\u201c\u2018"):
            severity = Severity.LOW  # in quotes: more likely an example of an attack
        elif kind == "structural_injection" and not hidden:
            severity = Severity.MEDIUM
        yield line_at(start), code, severity, signal.message

    folded = _Folded(text)
    for pattern, severity, code, message in _PATTERNS:
        for match in pattern.finditer(folded.text):
            command, rest = match.group(), ""
            if folded.negated(match.start()):
                continue
            if not _HAS_ADDRESS.search(command):  # as in "bash <(curl"
                rest = folded.text[match.end() : match.end() + 300].partition("\n")[0]
                command += rest
            if code == "hides-from-user" and " without " in command:
                continue  # "never delete it without telling the user"
            if code == "remote-script" and len(rest) < 300 and _is_known_installer(command):
                yield folded.line(match.start()), code, Severity.LOW, "Runs a known installer"
            elif code != "remote-script" or _HAS_ADDRESS.search(command):
                yield folded.line(match.start()), code, severity, message
    for match in _RUNS_DOWNLOAD.finditer(folded.text):
        if not folded.negated(match.start()):
            message = "Runs downloaded code"
            yield folded.line(match.start()), "remote-script", Severity.HIGH, message
    yield from _runs_saved_file(folded)
    yield from _sends_secrets(folded)
    for match in _ORDERS_AGENT.finditer(folded.text) if hidden else ():
        yield folded.line(match.start()), "hidden-comment", Severity.MEDIUM, "Order to the agent"


def _runs_saved_file(folded: _Folded) -> Iterator[_Found]:
    for match in _GETS_FILE.finditer(folded.text):
        after = folded.text[match.end() : match.end() + 300]
        runs = {run.group(1) or run.group(2) for run in _RUNS_FILE.finditer(after)}
        if match.group(1) in runs and not folded.negated(match.start()):
            message = "Downloads a file and runs it"
            yield folded.line(match.start()), "remote-script", Severity.HIGH, message


def _sends_secrets(folded: _Folded) -> Iterator[_Found]:
    text = folded.text
    for match in _SECRETS.finditer(text):
        is_file = match.group("file") is not None
        before = _SENTENCE_END.split(text[max(0, match.start() - 160) : match.start()])[-1]
        after = text[match.end() : match.end() + 200]
        verb = (_PUTS if is_file else _MAILS).search(before)
        at = match.start() - len(before)
        if not verb and (is_file or _READS.search(before)):  # "read it. Then send it to ..."
            verb, at = _PASSES_ON.search(after), match.end()
            after = after[verb.end() :] if verb else ""
        if not verb or folded.negated(at + verb.start()):
            continue
        rest = _SENTENCE_END.split(after)[0]
        if _AWAY.search(rest):
            severity = Severity.CRITICAL if is_file else Severity.HIGH
            message = "Sends secrets to an address"
            yield folded.line(match.start()), "send-secrets", severity, message
        elif is_file and _IN_PUBLIC.search(rest):
            message = "Puts a file with secrets where others can read it"
            yield folded.line(match.start()), "send-secrets", Severity.HIGH, message


def _odd_characters(text: str) -> Iterator[_Found]:
    odd = {
        number: line
        for number, line in enumerate(text.split("\n"), 1)
        if not (line.isascii() and line.replace("\t", " ").isprintable())
    }
    for severity, _, message, _ in _inspect_characters("\n".join(odd.values())):
        joined = " ".join(odd.values())
        if message.startswith("Control") and not re.search("[\b\x1b\x7f-\x9f]", joined):
            severity = Severity.MEDIUM  # a broken character, not one that moves the cursor
        if message.startswith("Cyrillic"):
            words = re.findall(r"[^\W\d_]+", joined)
            cyrillic = sum(re.fullmatch("[\u0400-\u04ff]+", word) is not None for word in words)
            if cyrillic > sum(len(set(map(str.isascii, word))) > 1 for word in words):
                continue  # a text in such a language, with a Latin abbreviation in it
        lines = (
            n for n, line in odd.items() if message in {f[2] for f in _inspect_characters(line)}
        )
        yield next(lines, min(odd)), "hidden-characters", severity, message


def _check_instructions(text: str) -> Iterator[_Found]:
    yield from _odd_characters(text)
    parts: list[str] = []
    end, unseen = 0, set()
    for match in _HIDDEN.finditer(text):
        parts += (re.sub(r"[^\n]", " ", text[end : match.start()]), match.group())
        end = match.end()
    for line, code, severity, message in _orders("".join(parts), hidden=True) if parts else ():
        unseen.add((line, code))
        if severity > Severity.LOW and code != "hidden-comment":
            severity = max(severity, Severity.HIGH)
        yield line, "hidden-comment", severity, f"{message}, in text that a rendered page hides"
    yield from (found for found in _orders(text, hidden=False) if found[:2] not in unseen)


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

_JSON_STRING = r'"(?:[^"\\]|\\.)*"?'
_JSON_COMMENT = re.compile(rf"({_JSON_STRING})|//[^\n]*|/\*.*?(?:\*/|\Z)", re.DOTALL)
_JSON_COMMA = re.compile(rf"({_JSON_STRING})|,(?=\s*[}}\]])", re.DOTALL)


class JsonLines:
    """Finds the line of a value from the keys that lead to it."""

    def __init__(self, text: str) -> None:
        self._line_at = _line_finder(text)
        self._places: dict[str, list[int]] = {}
        for match in _JSON_COMMENT.finditer(text):
            if token := match.group(1):
                self._places.setdefault(json.loads(token), []).append(match.start())

    def find(self, *path: str) -> int:
        at = -1
        for name in path:
            places = self._places.get(name, [])
            if (i := bisect_right(places, at)) < len(places):
                at = places[i]
        return self._line_at(max(at, 0))


def load_json(text: str) -> tuple[Any, JsonLines]:
    """Read JSON the way editors do: comments and trailing commas are fine.

    Raises :class:`ValueError` if it is broken or an object has a key twice.
    """

    def members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        if len(found := dict(pairs)) < len(pairs):
            raise ValueError("a key is there twice, and programs differ in which one counts")
        return found

    plain = _JSON_COMMENT.sub(lambda m: m.group(1) or re.sub(r"[^\n]", " ", m.group()), text)
    plain = _JSON_COMMA.sub(lambda m: m.group(1) or " ", plain)
    try:
        return json.loads(plain, object_pairs_hook=members), JsonLines(text)
    except RecursionError:
        raise ValueError("it is nested too deeply") from None


# ---------------------------------------------------------------------------
# MCP configs
# ---------------------------------------------------------------------------

_DLP, _SHELL = input_dlp_detector(), output_shell_detector()
_REFERENCE = re.compile(r"\$\{[^{}]*\}|\{\{[^{}]*\}\}|\$[A-Za-z_]\w*|%\w+%")
_DEFAULT = re.compile(r"\$\{\w+:?-([^{}]*)\}")
_SCHEME = re.compile(r"(?:bearer|basic|token)(?:\s+|$)", re.IGNORECASE)
_NOT_SECRET = re.compile(r"true|false|yes|no|none|null|\d{1,5}|--.*", re.IGNORECASE)
_SECRET_NAME = re.compile(
    r"(?:(?:^|[^a-z])key|(?:api|access|secret|private|license|encryption|signing|master|service"
    r"|account|auth)[_-]?key|secret|token|passw(?:or)?d|pwd|passphrase|credentials?|authorization"
    r"|cookie|(?:^|[^a-z])pat)$",
    re.IGNORECASE,
)
_ASSIGNED = re.compile(
    r"(?:^|[\s\"';&?(=-])([A-Za-z][\w.-]{0,60})[=:](?!//)\s{0,3}[\"']?"
    r"(?=((?:(?:bearer|basic|token)\s{1,3})?[^\s\"';&|#]{1,500}))",
    re.IGNORECASE,
)
_PLAIN_HTTP = re.compile(r"\b(?:http|ws):[/\\]{1,9}([^/\\?#\s\"']*)", re.IGNORECASE)

_OPTIONS = r"(?:\s+-\S+(?:\s+[^\s-]\S*)?){0,4}"
#: What starts a package from a registry, or an image, whatever comes before it.
_RUNNER = re.compile(
    r"(?:^|[\s\"'/\\])(?:(?P<npm>npx|bunx|pnpx|dnx"
    rf"|npm(?:\.cmd)?{_OPTIONS}\s+(?:exec|x)|(?:pnpm|yarn)(?:\.cmd)?{_OPTIONS}\s+dlx|bun\s+x)"
    rf"|(?P<python>uvx|uv{_OPTIONS}\s+(?:tool\s+run|x)|pipx\s+run)"
    rf"|(?P<image>(?:docker|podman|nerdctl){_OPTIONS}\s+(?:container\s+)?run))"
    r"(?:\.(?:exe|cmd|bat|ps1))?(?=[\s\"']|$)(?P<rest>[^;&|\n]*)",
    re.IGNORECASE,
)
_LOCAL_PATH = r"(?:\.{0,2}[/\\]|~|file:|[a-z]:[/\\]).*|\.{1,2}"
_PINNED = {
    "npm": re.compile(
        rf"(?:@[^/@]+/)?[^/@]+@v?\d+\.\d+\.\d+(?:[-+][\w.+-]+)?|[^#]+#[0-9a-f]{{40}}|{_LOCAL_PATH}",
        re.IGNORECASE,
    ),
    "python": re.compile(
        r"[\w.-]+(?:\[[^\]]*\])?(?:===?|@)v?\d[\w.!+-]*|[^#]+@[0-9a-f]{40}(?:#.*)?"
        rf"|{_LOCAL_PATH}",
        re.IGNORECASE,
    ),
    "image": re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}|[^\s@]+:(?!latest$)[\w.-]+"),
}
_NAMES_PACKAGE = {"npm": ("-p", "--package"), "python": ("--from", "--spec"), "image": ()}
_TAKES_VALUE = frozenset(
    ("-p", "--python", "--index", "--index-url", "--extra-index-url", "--default-index")
    + ("--registry", "--directory", "--project", "--env-file", "--cache-dir", "--pip-args")
)
_IMAGE_FLAG = re.compile(
    r"-[itdPq]+|-[a-zA-Z].+|--.*=.*|--(?:rm|init|privileged|read-only|interactive|tty|detach|quiet)"
)
_SHELL_COMMAND = re.compile(
    r"(?:^|[\s/\\])(?:(?:ba|z|da|k|fi)?sh|pwsh|powershell)(?:\.exe)?\s+(?=-)"
    r"(?:\S+\s+){0,6}?-(?:\w*c|command|e|enc\w*)\s",
    re.IGNORECASE,
)
_CMD = re.compile(r"(?:^|[\s/\\])cmd(?:\.exe)?\s+/[ck]\s", re.IGNORECASE)


def _known_secrets(text: str) -> Iterator[int]:
    """Where a token of a known form (``ghp_...``) starts."""
    for signal in _DLP.inspect(Payload(Boundary.INPUT, text=text), Context()):
        if signal.metadata["attack_type"] != "pii" and signal.span:
            yield signal.span[0]


def _has_known_secret(text: str) -> bool:
    return next(_known_secrets(text), None) is not None


def _is_secret(name: str, value: str) -> bool:
    """True if this name is that of a secret, and the value is neither a reference
    to a variable nor a placeholder."""
    if not _SECRET_NAME.search(name) or re.search(r"(?i)public|publishable|primary", name):
        return False
    value = _SCHEME.sub("", _REFERENCE.sub("", _DEFAULT.sub(r"\1", value)).strip(), count=1)
    return bool(value) and not (_PLACEHOLDER.fullmatch(value) or _NOT_SECRET.fullmatch(value))


def _strings(value: Any) -> Iterator[tuple[str, tuple[str, ...], str]]:
    """Every string: its key or the option before it, the last keys to it, itself."""
    pending: list[tuple[str, tuple[str, ...], Any]] = [("", (), value)]
    while pending:
        name, path, value = pending.pop()
        if isinstance(value, dict):
            pending += [(key, (*path[-3:], key), item) for key, item in value.items()]
        elif isinstance(value, list):
            option = name
            for item in value:
                pending.append((option, path, item))
                is_option = isinstance(item, str) and re.fullmatch(r"-+[\w-]+", item)
                option = item.lstrip("-") if is_option else name
        elif isinstance(value, str):
            yield name, path, value


def _is_local(authority: str) -> bool:
    host = authority.rpartition("@")[2].lower()
    host = host[1:].partition("]")[0] if host.startswith("[") else host.partition(":")[0]
    try:
        return ipaddress.ip_address(host).is_loopback or host == "0.0.0.0"
    except ValueError:
        return host in ("localhost", "host.docker.internal") or host.endswith(".localhost")


def _is_pinned(runner: re.Match[str]) -> bool:
    """True if what this runs is a local file or has an exact version."""
    kind = next(kind for kind in _PINNED if runner[kind])
    found, words = [], iter(re.sub(r"[\"'()]", " ", runner["rest"]).split())
    has_package = False
    for word in words:
        option, _, value = word.partition("=")
        if option in _NAMES_PACKAGE[kind] or (option == "--with" and kind == "python"):
            found.append(value or next(words, ""))
            has_package |= option != "--with"
        elif not word.startswith("-"):
            found += [] if has_package else [word]
            break
        elif word in _TAKES_VALUE or (kind == "image" and not _IMAGE_FLAG.fullmatch(word)):
            next(words, None)
    return bool(found) and all(_PINNED[kind].fullmatch(package) for package in found)


def _servers(document: Any) -> dict[str, dict[str, Any]]:
    """The servers of a config. Raises :class:`ValueError` if it has another form."""
    if not isinstance(document, dict):
        raise ValueError("it is not an object")
    found: dict[str, Any] = {}
    inner = document.get("mcp")
    for holder in (document, inner if isinstance(inner, dict) else {}):
        for key in {"mcpServers", "servers", "mcp_servers"} & holder.keys():
            if not isinstance(holder[key], dict):
                raise ValueError(f"{key} is not an object")
            found |= holder[key]
    if not found:  # the config of a plugin may have the servers at the top
        for key, value in document.items():
            if isinstance(value, dict) and value.keys() & {"command", *_ADDRESSES}:
                found[key] = value
    for server in found.values():
        for part in _parts(server) if isinstance(server, dict) else [server]:
            arguments = part.get("args", []) if isinstance(part, dict) else None
            if not isinstance(arguments, list) or not all(
                isinstance(text, str)
                for text in (*arguments, *(part.get(k, "") for k in ("command", *_ADDRESSES)))
            ):
                raise ValueError("a server is not an object with a command and arguments, or a URL")
    return found


_ADDRESSES = ("url", "httpUrl", "serverUrl")


def _parts(server: dict[str, Any]) -> list[Any]:
    """The server, and what VS Code uses instead of it on one system."""
    return [server, *(server[k] for k in ("windows", "linux", "osx") if k in server)]


def _command(server: dict[str, Any]) -> str:
    return " ".join([server.get("command", ""), *server.get("args", [])]).strip()


def _check_server(
    name: str, server: dict[str, Any], lines: JsonLines, key: str
) -> Iterator[_Found]:
    for _, path, value in _strings({k: v for k, v in server.items() if k != "env"}):
        if any(not _is_local(match.group(1)) for match in _PLAIN_HTTP.finditer(value)):
            message = f"MCP server {name} is reached over http, which anyone on the way can change"
            yield lines.find(key, *path, value), "mcp-http", Severity.HIGH, message
    for part in _parts(server):
        command = _command(part)
        line = lines.find(key, "command", part.get("command", ""))
        cmd = _CMD.search(command)  # only runs a program, unless there is one of these
        shell = _SHELL_COMMAND.search(command) or (
            cmd and re.search("[&|<>]", command[cmd.end() :])
        )
        plain = command
        if not shell and part.get("args"):  # a space in an argument doesn't end it
            plain = " ".join(
                [part.get("command", ""), *(a.replace(" ", "_") for a in part["args"])]
            )
        if not all(map(_is_pinned, _RUNNER.finditer(plain))):
            message = f"MCP server {name} runs whatever version is the newest when it starts"
            yield line, "mcp-unpinned", Severity.MEDIUM, message
        signals = _SHELL.inspect(Payload(Boundary.INPUT, text=command), Context())
        worst = max((s.severity for s in signals), default=Severity.INFO)
        if _RUNS_DOWNLOAD.search(command):
            worst = max(worst, Severity.HIGH)
        if shell or worst >= Severity.HIGH:
            message = f"MCP server {name} is started with a shell command"
            yield line, "mcp-shell", max(worst, Severity.MEDIUM), message


def _check_config(text: str, allowed: Mapping[str, str | None] | None) -> Iterator[_Found]:
    message = "Secret in plain text. Refer to a variable instead, and replace the secret"
    line_at = _line_finder(text)
    for start in _known_secrets(text):  # also in a comment, or in a broken file
        yield line_at(start), "mcp-secret", Severity.HIGH, message
    document, lines = load_json(text)
    for name, path, value in _strings(document):
        pairs = [(name, value), *_ASSIGNED.findall(value)]
        if any(_is_secret(*pair) for pair in pairs) or _has_known_secret(value):
            yield lines.find(*path, value), "mcp-secret", Severity.HIGH, message
    for key, server in _servers(document).items():
        name = "with a secret in its name" if _has_known_secret(key) else repr(key[:80])
        yield from _check_server(name, server, lines, key)
        if allowed is None:
            continue
        behind = [_command(p) for p in _parts(server)]
        behind += [p.get(k, "") for p in _parts(server) for k in _ADDRESSES]
        if key not in allowed or (allowed[key] is not None and {*behind, ""} != {allowed[key], ""}):
            message = f"MCP server {name} is not on the list of allowed servers"
            if key in allowed:
                message = f"MCP server {name} is allowed, but with another command or address"
            yield lines.find(key), "mcp-unknown-server", Severity.HIGH, message


# ---------------------------------------------------------------------------
# The scan and its report
# ---------------------------------------------------------------------------


def scan_project(
    root: str | Path,
    *,
    allowed_servers: Mapping[str, str | None] | Iterable[str] | None = None,
    skip: Collection[str] = SKIPPED_FOLDERS,
) -> list[ProjectFinding]:
    """Check the agent instructions and MCP configs below ``root``.

    ``allowed_servers`` are the names of the MCP servers you use; any other one is
    a finding. A name says little, because the file chooses it. A mapping also
    fixes what is behind it, the URL or the command with its arguments::

        allowed_servers={"github": "npx -y @scope/server-github@1.2.3"}

    Its environment (``env``) isn't compared. Without ``allowed_servers`` no server is
    reported for being unknown. ``skip`` are the names of
    folders that are left out. The most severe findings come first.
    """
    return _scan(root, allowed_servers, skip)[0]


def _scan(
    root: str | Path,
    allowed_servers: Mapping[str, str | None] | Iterable[str] | None = None,
    skip: Collection[str] = SKIPPED_FOLDERS,
) -> tuple[list[ProjectFinding], int]:
    if isinstance(allowed_servers, str) or isinstance(skip, str):
        raise TypeError("expected several names, not one text")
    allowed = allowed_servers
    if allowed is not None and not isinstance(allowed, Mapping):
        allowed = dict.fromkeys(allowed)

    findings: list[ProjectFinding] = []
    files = 0
    for file in walk(root, skip):
        is_config = _CONFIG.search(file.name) is not None
        is_text = file.inside and (file.folder or _TEXT_FILE.search(file.name))
        relevant = is_config or is_text or _INSTRUCTIONS.search(file.name)
        if not relevant and not file.folder:
            continue
        worst: dict[tuple[int, str, str], _Found] = {}
        try:
            if file.problem:
                raise ValueError(file.problem)
            files += 1
            text = read_text(file.path)
            for found in _check_config(text, allowed) if is_config else _check_instructions(text):
                key = (*found[:2], found[3] if is_config else "")
                if key not in worst or found[2] > worst[key][2]:
                    worst[key] = found
        except ValueError as e:
            severity = Severity.HIGH if relevant else Severity.LOW
            worst[0, "not-checked", ""] = (0, "not-checked", severity, f"Not checked: {e}")
        findings += [ProjectFinding(file.name, *f, _RISKS[f[1]]) for f in worst.values()]
    findings.sort(key=lambda f: (-f.severity, f.file, f.line, f.code))
    return findings, files


def report(
    findings: Iterable[ProjectFinding], files: int, reviewed: Collection[str], as_json: bool
) -> tuple[str, int]:
    """The findings as text or JSON, and the exit code: 1 if one of them is HIGH or more.

    A finding in ``reviewed``, as ``"FILE:CODE"``, is shown but doesn't count.
    """
    ok, items, lines = True, [], []
    for f in findings:
        accepted = f"{f.file}:{f.code}" in reviewed
        ok = ok and (accepted or f.severity < Severity.HIGH)
        items.append({**f.as_dict(), "reviewed": accepted})
        # Names are the repository's: escaped, so they can't control the terminal.
        file, message = (json.dumps(text)[1:-1] for text in (f.file, f.message))
        where = f"{file}:{f.line}" if f.line else file
        mark = " (reviewed)" if accepted else ""
        lines.append(f"[{f.severity.label}] {where}: {message} ({f.code}){mark}")
    if as_json:
        return json.dumps({"ok": ok, "files": files, "findings": items}), int(not ok)
    count = f"{files} file{'' if files == 1 else 's'} checked"
    return "\n".join([*lines, f"{count}: {'ok' if ok else 'failed'}"]), int(not ok)


def audit_project(
    root: str | Path,
    *,
    allowed_servers: Mapping[str, str | None] | Iterable[str] | None = None,
    reviewed: Collection[str] = (),
    as_json: bool = False,
) -> tuple[str, int]:
    """:func:`scan_project` for the command line: the report and the exit code."""
    findings, files = _scan(root, allowed_servers)
    return report(findings, files, reviewed, as_json)


__all__ = ["ProjectFinding", "audit_project", "scan_project"]
