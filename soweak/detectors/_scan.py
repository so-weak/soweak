"""Run a regex over a text and over what the text says once disguises are undone."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass

from soweak.normalize import NormalizedText, decode_runs, normalize


@dataclass(frozen=True)
class Hit:
    """A match. ``span`` always refers to the original text."""

    span: tuple[int, int]
    #: What the regex matched, after normalising or decoding.
    text: str
    #: "base64" or "percent" when the match was inside an encoded passage; the
    #: span then covers that whole passage.
    encoding: str | None = None


class ScanText:
    """One text, prepared once and then searched by many patterns."""

    def __init__(self, text: str, undo_disguises: bool) -> None:
        self._raw = text
        self._plain = NormalizedText(text)
        self._decoded: list[tuple[tuple[int, int], str, str]] = []
        if undo_disguises:
            self._plain = normalize(text)
            self._decoded = [
                ((run.start, run.end), normalize(run.text).text, run.encoding)
                for run in decode_runs(text)
            ]

    def finditer(self, regex: re.Pattern[str]) -> Iterator[Hit]:
        starts: list[int] = []
        ends: list[int] = []
        for match in regex.finditer(self._raw):
            starts.append(match.start())
            ends.append(match.end())
            yield Hit(match.span(), match.group())

        def is_new(span: tuple[int, int]) -> bool:
            before_end = bisect_left(starts, span[1])
            return before_end == 0 or ends[before_end - 1] <= span[0]

        if self._plain.text != self._raw:
            for match in regex.finditer(self._plain.text):
                span = self._plain.original_span(*match.span())
                if is_new(span):
                    yield Hit(span, match.group())
        for span, text, encoding in self._decoded:
            found = regex.search(text)
            if found and is_new(span):
                yield Hit(span, found.group(), encoding)
