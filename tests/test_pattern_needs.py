"""``Pattern.needs`` only saves time: it must never hide a match."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from soweak import Boundary, Context, Payload, Severity
from soweak.core.types import OwaspCategory
from soweak.detectors import (
    OUTPUT_DLP_PACK,
    OUTPUT_HTML_PACK,
    OUTPUT_SHELL_PACK,
    OUTPUT_SQL_PACK,
    PROMPT_INJECTION_PACK,
    SYSTEM_PROMPT_EXTRACTION_PACK,
    Pattern,
    PatternMatchDetector,
    PatternPack,
)

try:
    from re import _constants as ops  # type: ignore[attr-defined]
    from re import _parser as parser  # type: ignore[attr-defined]
except ImportError:  # Python 3.10
    import sre_constants as ops  # type: ignore[no-redef]
    import sre_parse as parser  # type: ignore[no-redef]

PACKS = (
    PROMPT_INJECTION_PACK,
    SYSTEM_PROMPT_EXTRACTION_PACK,
    OUTPUT_DLP_PACK,
    OUTPUT_HTML_PACK,
    OUTPUT_SQL_PACK,
    OUTPUT_SHELL_PACK,
)
WITH_NEEDS = [
    pytest.param(pattern, id=f"{pack.name}: {pattern.description}")
    for pack in PACKS
    for pattern in pack.patterns
    if pattern.needs
]


def always_contains(items: list[Any], needs: tuple[str, ...], run: str = "") -> bool:
    """Whether every string the parsed regex can match contains one of ``needs``.

    ``run`` is the literal text right before ``items``. False when unsure.
    """
    if any(need in run for need in needs):
        return True
    if not items:
        return False
    (op, arg), rest = items[0], items[1:]
    if op is ops.LITERAL:
        return always_contains(rest, needs, run + chr(arg).lower())
    if op is ops.SUBPATTERN:
        return always_contains([*arg[3], *rest], needs, run)
    if op is ops.BRANCH:
        return all(always_contains([*branch, *rest], needs, run) for branch in arg[1])
    if op is ops.IN and all(kind is ops.LITERAL for kind, _ in arg):
        return all(always_contains([choice, *rest], needs, run) for choice in arg)
    if op in (ops.AT, ops.ASSERT, ops.ASSERT_NOT):  # matches no characters itself
        return always_contains(rest, needs, run)
    if op in (ops.MAX_REPEAT, ops.MIN_REPEAT):
        least, _, body = arg
        if least and always_contains([*body], needs, run):
            return True
        skipped = least > 0 or always_contains(rest, needs, run)
        return skipped and always_contains(rest, needs)
    return always_contains(rest, needs)  # some other character


@pytest.mark.parametrize("pattern", WITH_NEEDS)
def test_every_match_contains_one_of_the_needed_words(pattern: Pattern) -> None:
    tree = parser.parse(pattern.regex, pattern.flags)
    assert always_contains([*tree], pattern.needs)
    assert all(need == need.casefold() for need in pattern.needs)


def test_the_proof_notices_a_missing_word() -> None:
    def proves(regex: str, *needs: str) -> bool:
        return always_contains([*parser.parse(regex)], needs)

    assert proves(r"\b(?:ignore|include)s?\s+x", "ignore", "include")
    assert not proves(r"\b(?:ignore|include)s?\s+x", "ignore")
    assert not proves(r"(?:ignore)?\s+x", "ignore")
    assert not proves(r"ign\w?ore", "ignore")
    assert proves(r"gh[op]_", "gho_", "ghp_")


def test_results_are_the_same_without_needs() -> None:
    data = Path(__file__).parent / "data" / "self_written_prompts.json"
    prompts = json.loads(data.read_text(encoding="utf-8"))
    texts = [t for kind in ("attacks", "harmless") for v in prompts[kind].values() for t in v]
    texts += prompts["harmless_output"]
    for pack in PACKS:
        slow = replace(pack, patterns=tuple(replace(p, needs=()) for p in pack.patterns))
        for text in (*texts, *map(str.upper, texts), "\n".join(texts)):
            payload = Payload(Boundary.INPUT, text=text)
            expected = list(PatternMatchDetector(slow).inspect(payload, Context()))
            assert list(PatternMatchDetector(pack).inspect(payload, Context())) == expected


@pytest.mark.parametrize(
    "text", ["KISS", "ki\u017f\u017f", "\u212ai\u017fs", "k\u0131ss", "K\u0130SS"]
)
def test_letters_that_only_match_when_ignoring_case(text: str) -> None:
    """The Kelvin sign is a k to a regex that ignores case, and so on."""
    assert re.search("kiss", text, re.IGNORECASE)
    pattern = Pattern("kiss", Severity.HIGH, "x", needs=("kiss",))
    pack = PatternPack("p", OwaspCategory.LLM01_PROMPT_INJECTION, (pattern,))
    signals = PatternMatchDetector(pack).inspect(Payload(Boundary.INPUT, text=text), Context())
    assert list(signals)


def test_ordinary_text_skips_most_patterns() -> None:
    text = "Could you help me plan a week of vegetarian dinners for four people?"
    patterns = [p for pack in PACKS[:2] for p in pack.patterns]
    searched = [p for p in patterns if not p.needs or any(need in text.lower() for need in p.needs)]
    assert len(searched) <= 5, [p.description for p in searched]
