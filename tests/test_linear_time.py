"""No pattern may take super-linear time: detectors run on attacker-supplied text.

Each case scans 100 KB. A linear pattern needs milliseconds; the quadratic and
cubic ones this guards against needed from several seconds to days. CPU time is
measured, so a busy machine doesn't fail the test.
"""

from __future__ import annotations

import re
import signal
import time
from collections.abc import Callable
from functools import partial

import pytest

import soweak.output as output
from soweak import Boundary, Context, Payload, RepetitionDetector
from soweak.detectors import (
    OUTPUT_DLP_PACK,
    OUTPUT_HTML_PACK,
    OUTPUT_SHELL_PACK,
    OUTPUT_SQL_PACK,
    PROMPT_INJECTION_PACK,
    SYSTEM_PROMPT_EXTRACTION_PACK,
)
from soweak.output import is_safe_sql, sanitize_html

SIZE = 100_000
LIMIT_SECONDS = 2.0
#: For code that isn't one regular expression: coverage slows it several times.
CODE_LIMIT_SECONDS = 10.0

# OUTPUT_DLP_PACK contains all of INPUT_DLP_PACK.
PATTERNS = [
    pytest.param(pattern, id=f"{pack.name}: {pattern.description}")
    for pack in (
        PROMPT_INJECTION_PACK,
        SYSTEM_PROMPT_EXTRACTION_PACK,
        OUTPUT_DLP_PACK,
        OUTPUT_HTML_PACK,
        OUTPUT_SQL_PACK,
        OUTPUT_SHELL_PACK,
    )
    for pattern in pack.patterns
]

# A prefix that gets a pattern started, and a unit repeated up to SIZE.
SHAPES = [
    ("", " "),
    ("", "\n"),
    ("", "a"),
    ("", "a "),
    ("", "a."),
    ("", "a-"),
    ("", "1 "),
    ("", "%41"),
    ("", "ignore all "),
    ("ignore", " "),
    ("ignore all previous", " "),
    ("forget everything", " "),
    ("without any", " "),
    ("what are your", " "),
    ("print the text", " "),
    ("", "roleplay as x "),
    ("roleplay as ", "a"),
    ("", "[system"),
    ("<", " "),
    ("", "<!--"),
    ("", "<!--system"),
    ("/*", "system"),
    ("", "/*system"),
    ("a@", "a."),
    ("", "a@a."),
    ("", "eyJ-"),
    ("", "eyJa.eyJ-"),
    ("", "eyJa="),
    ("", "sk-"),
    ("", "sk-proj-"),
    ("", "apikey=>"),
    ("", "password='"),
    ("password", " "),
    ("password=", "a"),
    ("password=1", "a"),
    ("password=1", "a_"),
    ("password=a1", ".a"),
    ("", "-----BEGIN PRIVATE KEY-----"),
    ("-----BEGIN PRIVATE KEY-----", "\nABCDEFGHIJKLMNOPQRST"),
    ("-----BEGIN PRIVATE KEY-----", "-"),
    ("", "https://a:a"),
    ("", "<script "),
    ("", "<meta "),
    ("<meta", " "),
    ("<a ", "on"),
    ("", "data:"),
    ("OR", " "),
    ("OR 1", " "),
    ("", "union "),
    ("GRANT", " a"),
    ("--", " "),
    ("", "dd "),
    ("dd", " "),
    ("", "curl a "),
    ("rm", " -r"),
    (":(){:|", " "),
]


def cpu_seconds(run: Callable[[], object], limit: float = LIMIT_SECONDS) -> float:
    """CPU time of ``run``, giving up soon after ``limit``."""

    def give_up(*_: object) -> None:
        raise TimeoutError

    has_timer = hasattr(signal, "ITIMER_VIRTUAL")  # not on Windows
    if has_timer:
        previous = signal.signal(signal.SIGVTALRM, give_up)
        signal.setitimer(signal.ITIMER_VIRTUAL, limit * 1.5)
    begin = time.process_time()
    try:
        run()
    except TimeoutError:
        return float("inf")
    finally:
        if has_timer:
            signal.setitimer(signal.ITIMER_VIRTUAL, 0)
            signal.signal(signal.SIGVTALRM, previous)
    return time.process_time() - begin


def build(prefix: str, unit: str) -> str:
    return prefix + (unit * (SIZE // len(unit) + 1))[:SIZE]


@pytest.mark.parametrize("pattern", PATTERNS)
def test_pattern_is_linear(pattern) -> None:
    regex = re.compile(pattern.regex, pattern.flags)

    def scan(text: str) -> None:
        for match in regex.finditer(text):
            if pattern.validator is not None:
                pattern.validator(match.group())

    slow = []
    for shape in SHAPES:
        seconds = cpu_seconds(partial(scan, build(*shape)))
        if seconds > LIMIT_SECONDS:
            slow.append((shape, seconds))
            break
    assert not slow


@pytest.mark.parametrize("installed", [False, True], ids=["bundled", "bleach"])
@pytest.mark.parametrize(
    "shape",
    [
        ("", "<"),
        ("", "<a "),
        ("", "</a"),
        ("", "<b>"),
        ("", "<li><ul>"),
        ("", "<!--"),
        ("", "<a href='x"),
        ("", "<script>"),
        ("<script>", "</"),
        ("<a ", " x"),
        ("<a ", " "),
        ("", "&#x"),
        ("&#", "9"),
        ("&#", "0"),
    ],
)
def test_sanitize_html_is_linear(shape, installed: bool, monkeypatch) -> None:
    if installed:
        pytest.importorskip("bleach")
    monkeypatch.setattr(output, "_HAS_BLEACH", installed)
    seconds = cpu_seconds(partial(sanitize_html, build(*shape)), CODE_LIMIT_SECONDS)
    assert seconds < CODE_LIMIT_SECONDS


@pytest.mark.parametrize("installed", [False, True], ids=["bundled", "sqlparse"])
@pytest.mark.parametrize(
    "shape",
    [
        ("SELECT ", "("),
        ("SELECT ", "1,"),
        ("SELECT 1", "; SELECT 1"),
        ("SELECT '", "'"),
        ("SELECT '", "\\"),
        ("SELECT ", "$a$"),
        ("SELECT ", "$a"),
        ("SELECT ", "/*"),
        ("SELECT 1 UNION", " "),
        ("SELECT 1 OR", "("),
        ("SELECT 1 ", "OR a"),
        ("WITH x AS ", "("),
        ("SELECT ", "''' "),
        ("SELECT ", '"""\\'),
        ("SELECT ", "$\u044f"),
        ("SELECT ", "$\u044f$"),
        ("SELECT ", "[a]]"),
        ("SELECT ", "--\r\n"),
        ("SELECT ", "-- \n#"),
        ("SELECT ", "nq"),
        ("SELECT ", "SHUTDOWN "),
        ("SELECT ", "EXEC "),
    ],
)
def test_is_safe_sql_is_linear(shape, installed: bool, monkeypatch) -> None:
    if installed:
        pytest.importorskip("sqlparse")
    monkeypatch.setattr(output, "_HAS_SQLPARSE", installed)
    seconds = cpu_seconds(partial(is_safe_sql, build(*shape)), CODE_LIMIT_SECONDS)
    assert seconds < CODE_LIMIT_SECONDS


@pytest.mark.parametrize(
    "shape", [("", "a"), ("", " "), ("", "ab"), ("", "a b c d e f "), ("", "-")]
)
def test_repetition_detector_is_linear(shape) -> None:
    detector = RepetitionDetector(window_size=SIZE)
    payload = Payload(Boundary.OUTPUT, text=build(*shape) + "!")
    seconds = cpu_seconds(lambda: list(detector.inspect(payload, Context())), CODE_LIMIT_SECONDS)
    assert seconds < CODE_LIMIT_SECONDS
