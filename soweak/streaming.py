"""LLM10 streaming protections: repetition detection.

When an LLM gets stuck in a loop (the model emits the same sub-string over
and over), runtime costs balloon and the response is junk. The
:class:`RepetitionDetector` flags this from the streamed output so callers
can early-terminate.
"""

from __future__ import annotations

import re
from typing import Iterable, Iterator

from soweak.core.detector import Detector, Signal
from soweak.core.types import Boundary, Context, OwaspCategory, Payload, Severity


class RepetitionDetector(Detector):
    """Flag output whose tail contains the same substring repeated ``min_repeats`` times.

    Defaults are tuned to catch model-loop pathology rather than legitimate
    repetition (e.g. a list of bullet points). Tune ``window_size`` for your
    expected output length and ``min_repeats`` for tolerance.

    Units of a length in ``unit_sizes`` count from ``min_repeats`` repeats on.
    A unit of any other length, up to ``window_size / min_repeats``, counts
    once the loop fills half the window: "null, null, null, null, null" is
    data. Rules, indentation and zeros (no letters, or a single repeated
    character) have to fill the whole window.
    """

    def __init__(
        self,
        window_size: int = 400,
        min_repeats: int = 5,
        unit_sizes: tuple[int, ...] = (3, 5, 10, 20, 40),
        boundaries: tuple[Boundary, ...] = (Boundary.OUTPUT, Boundary.STREAM),
        name: str = "repetition",
    ) -> None:
        if min_repeats < 2:
            raise ValueError("min_repeats must be >= 2")
        self._window = window_size
        self._min_repeats = min_repeats
        self._unit_sizes = unit_sizes
        self._boundaries = boundaries
        self._name = name
        # Pre-compile one regex per unit size.
        self._patterns: tuple[re.Pattern[str], ...] = tuple(
            re.compile(rf"(.{{{n},{n}}})\1{{{min_repeats - 1},}}", re.DOTALL)
            for n in unit_sizes
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def category(self) -> OwaspCategory:
        return OwaspCategory.LLM10_UNBOUNDED_CONSUMPTION

    @property
    def boundaries(self) -> tuple[Boundary, ...]:
        return self._boundaries

    def inspect(self, payload: Payload, ctx: Context) -> Iterable[Signal]:
        return self._iter(payload)

    def _iter(self, payload: Payload) -> Iterator[Signal]:
        text = payload.text
        if not text:
            return
        # Inspect only the tail so the regex stays cheap on long outputs.
        tail = text[-self._window :] if len(text) > self._window else text
        for unit, loop in self._loops(tail):
            is_layout = len(set(unit)) == 1 or not any(map(str.isalpha, unit))
            if is_layout and len(loop) + len(unit) <= self._window:
                continue
            yield Signal(
                detector=self._name,
                category=OwaspCategory.LLM10_UNBOUNDED_CONSUMPTION,
                severity=Severity.HIGH,
                confidence=0.9,
                message=(
                    # The text may be a secret, and messages end up in logs.
                    f"Output repeats {self._min_repeats}+ times (unit={len(unit)} chars)"
                ),
                span=None,
                matched_text=loop[:80],
                metadata={
                    "unit_size": len(unit),
                    "unit": unit,
                    "repeats": loop.count(unit),
                },
            )
            return  # one hit is enough

    def _loops(self, tail: str) -> Iterator[tuple[str, str]]:
        """Each repeated unit in ``tail``, and the whole stretch it fills."""
        long_loop = self._long_loop(tail)
        if long_loop is not None:
            yield long_loop
        for pattern in self._patterns:
            for match in pattern.finditer(tail):
                yield match.group(1), match.group(0)

    def _long_loop(self, tail: str) -> tuple[str, str] | None:
        """A loop of any unit length that fills at least half the window.

        One that long crosses the middle of the tail and reaches a quarter of
        the window to one side of it. There, any few characters come back one
        unit further on, which is much cheaper to look for than every length.
        """
        half, middle = self._window // 2, len(tail) // 2
        longest = self._window // self._min_repeats
        probe = max(half // 2 - longest, 8)
        for start in (middle, middle - half // 2):
            if start < 0:
                continue
            piece = tail[start : start + probe]
            size = tail.find(piece, start + 1, start + longest + probe) - start
            if len(piece) < probe or size <= 0:
                continue
            begin, end = start, start
            while begin > 0 and tail[begin - 1] == tail[begin - 1 + size]:
                begin -= 1
            while end + size < len(tail) and tail[end] == tail[end + size]:
                end += 1
            end += size
            if end - begin >= max(half, size * self._min_repeats):
                return tail[begin : begin + size], tail[begin:end]
        return None


__all__ = ["RepetitionDetector"]
