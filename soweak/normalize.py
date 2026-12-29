"""Undo cheap disguises: invisible characters, look-alike letters and encodings.

``i\\u200bgnore``, ``ign\\u043ere`` (a Cyrillic o), ``&#105;gnore`` and fullwidth
letters all read as "ignore" to a model, but not to a pattern. :func:`normalize`
turns them into plain letters and maps every match back to the characters it
came from, so redaction removes the right part of the original text.
:func:`decode_runs` finds base64 and percent-encoded passages that decode to
readable text.

Not covered: leetspeak ("1gn0re"), letter-spaced words, ROT13, hex, and
encodings nested inside each other.
"""

from __future__ import annotations

import base64
import binascii
import html
import re
import unicodedata
import urllib.parse
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

# Characters that look like ASCII ones but that NFKC leaves alone. Escaped,
# because the whole point is that nobody can tell them apart in an editor.
_LOOK_ALIKE_GROUPS: tuple[tuple[str, str], ...] = (
    # Cyrillic
    (
        "\u0430\u0432\u0435\u043a\u043c\u043d\u043e\u0440\u0441\u0442\u0443\u0445"
        "\u0455\u0456\u0458\u0501\u051b\u051d\u04cf\u04bb",
        "abekmhopctyxsijdqwlh",
    ),
    (
        "\u0410\u0412\u0415\u041a\u041c\u041d\u041e\u0420\u0421\u0422\u0423\u0425"
        "\u0405\u0406\u0408\u051a\u051c\u04c0\u04ba",
        "ABEKMHOPCTYXSIJQWIH",
    ),
    # Greek
    (
        "\u03b1\u03b2\u03b5\u03b9\u03ba\u03bd\u03bf\u03c1\u03c4\u03c5\u03c7\u03b3\u03c9\u03b7",
        "abeikvoptuxywn",
    ),
    (
        "\u0391\u0392\u0395\u0396\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7",
        "ABEZHIKMNOPTYX",
    ),
    # Armenian
    ("\u0585\u057d\u0578\u0570\u0581\u0566", "ounhgq"),
    # Latin small capitals
    (
        "\u1d00\u0299\u1d04\u1d05\u1d07\u0262\u029c\u026a\u1d0a\u1d0b\u029f\u1d0d"
        "\u0274\u1d0f\u1d18\u0280\ua731\u1d1b\u1d1c\u1d20\u1d21\u028f\u1d22",
        "abcdeghijklmnoprstuvwyz",
    ),
    # Other Latin
    ("\u0131\u0251\u0261\u0269\u0142\u00f8\u0111\u0127", "iagilodh"),
    # Dashes, quotes
    (
        "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2018\u2019\u201a\u201b\u2032"
        "\u201c\u201d\u201e\u201f\u2033",
        "-------" + "'" * 5 + '"' * 5,
    ),
)
_LOOK_ALIKES: dict[str, str] = {
    char: plain
    for chars, plains in _LOOK_ALIKE_GROUPS
    for char, plain in zip(chars, plains, strict=True)
}

# Combining marks, variation selectors and blank fillers. Zero-width and bidi
# characters and the soft hyphen are covered by the Unicode category "Cf".
_IGNORABLE = re.compile(
    "[\u0300-\u036f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u1ab0-\u1aff\u1dc0-\u1dff"
    "\u20d0-\u20ff\u3164\ufe00-\ufe0f\ufe20-\ufe2f\uffa0\U000e0100-\U000e01ef]"
)

# Everything that may need changing: non-ASCII, control characters, entities.
_SUSPECT = re.compile(
    r"[^\t-\r -~]"
    r"|&(?:#(?:0{0,20}[0-9]{1,7}|[xX]0{0,20}[0-9a-fA-F]{1,6});?|[A-Za-z][A-Za-z0-9]{1,31};)"
)

_BASE64_RUN = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{16,}={0,2}")
_PERCENT_BYTE = re.compile(r"%[0-9A-Fa-f]{2}")
_NON_SPACE_RUN = re.compile(r"\S+")


@dataclass(frozen=True)
class NormalizedText:
    """Normalised text plus the mapping back to the original."""

    text: str
    #: (start, end, original start, original end) of each replaced piece, in order.
    _pieces: tuple[tuple[int, int, int, int], ...] = ()
    _starts: tuple[int, ...] = ()

    def original_span(self, start: int, end: int) -> tuple[int, int]:
        """Map ``text[start:end]`` to the slice of the original it came from."""
        if start >= end:
            position = self._locate(start)[0]
            return position, position
        return self._locate(start)[0], self._locate(end - 1)[1]

    def _locate(self, index: int) -> tuple[int, int]:
        """Original span of the single character at ``index``."""
        i = bisect_right(self._starts, index) - 1
        if i < 0:
            return index, index + 1
        _, end, original_start, original_end = self._pieces[i]
        if index < end:
            return original_start, original_end
        position = original_end + index - end
        return position, position + 1


@dataclass(frozen=True)
class DecodedRun:
    """An encoded passage: where it is in the text, and what it says."""

    start: int
    end: int
    text: str
    encoding: str


@lru_cache(maxsize=4096)
def _plain(char: str) -> str:
    if "\U000e0020" <= char <= "\U000e007e":  # tag characters: invisible ASCII
        return chr(ord(char) - 0xE0000)
    out = []
    for c in unicodedata.normalize("NFKC", char):
        c = _LOOK_ALIKES.get(c, c)
        if not c.isascii():
            if unicodedata.category(c) == "Cf" or _IGNORABLE.match(c):
                continue
            base = unicodedata.normalize("NFKD", c)[0]  # "\u00e9" -> "e"
            base = _LOOK_ALIKES.get(base, base)
            if base.isascii():
                c = base
        elif unicodedata.category(c) == "Cc" and not c.isspace():
            continue
        out.append(c)
    return "".join(out)


def normalize(text: str) -> NormalizedText:
    """Return ``text`` with disguised characters replaced by plain ones.

    Letters of other scripts stay as they are, apart from those that look like
    Latin letters. Text with nothing to change is returned as is.
    """
    parts: list[str] = []
    pieces: list[tuple[int, int, int, int]] = []
    copied = 0  # end of the original text already in ``parts``
    length = 0  # length of ``parts``
    for match in _SUSPECT.finditer(text):
        found = match.group()
        plain = "".join(map(_plain, html.unescape(found))) if found[0] == "&" else _plain(found)
        if plain == found:
            continue
        start, end = match.span()
        parts += (text[copied:start], plain)
        length += start - copied
        pieces.append((length, length + len(plain), start, end))
        length += len(plain)
        copied = end
    if not pieces:
        return NormalizedText(text)
    parts.append(text[copied:])
    return NormalizedText("".join(parts), tuple(pieces), tuple(p[0] for p in pieces))


def decode_runs(text: str) -> Iterator[DecodedRun]:
    """Yield base64 and percent-encoded passages that decode to readable text."""
    for match in _BASE64_RUN.finditer(text):
        decoded = _decode_base64(match.group())
        if decoded is not None:
            yield DecodedRun(match.start(), match.end(), decoded, "base64")
    if _PERCENT_BYTE.search(text):
        for match in _NON_SPACE_RUN.finditer(text):
            if _PERCENT_BYTE.search(match.group()):
                decoded = urllib.parse.unquote(match.group())
                yield DecodedRun(match.start(), match.end(), decoded, "percent")


def _decode_base64(run: str) -> str | None:
    data = run.rstrip("=").replace("-", "+").replace("_", "/")
    if len(data) % 4 == 1:  # impossible length: ignore the stray last character
        data = data[:-1]
    try:
        decoded = base64.b64decode(data + "=" * (-len(data) % 4)).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return None
    if not all(c.isprintable() or c.isspace() for c in decoded):
        return None
    words = sum(c.isalpha() or c.isspace() for c in decoded)
    return decoded if words >= 0.6 * len(decoded) else None


__all__ = ["DecodedRun", "NormalizedText", "decode_runs", "normalize"]
