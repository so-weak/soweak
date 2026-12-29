"""PatternMatchDetector: a regex-driven Detector.

One instance is created per :class:`PatternPack`. Compilation happens once at
construction time; ``inspect`` is hot-path and only does ``finditer``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

from soweak.core.detector import Detector, Signal
from soweak.core.types import Boundary, Context, OwaspCategory, Payload
from soweak.detectors._scan import ScanText
from soweak.detectors.patterns import Pattern, PatternPack


class PatternMatchDetector(Detector):
    """Run a :class:`PatternPack` against payload text and emit signals.

    With ``normalize`` (default: whatever the pack says) the patterns also run
    on the text with invisible characters, look-alike letters, HTML entities,
    base64 and percent-encoding undone. Spans refer to the original text.
    """

    def __init__(
        self,
        pack: PatternPack,
        boundaries: tuple[Boundary, ...] = (Boundary.INPUT,),
        name: str | None = None,
        normalize: bool | None = None,
    ) -> None:
        self._pack = pack
        self._normalize = pack.normalize if normalize is None else normalize
        self._boundaries = boundaries
        self._name = name or f"pattern-match[{pack.name}]"
        self._compiled: tuple[tuple[re.Pattern[str], Pattern], ...] = tuple(
            (re.compile(p.regex, p.flags), p) for p in pack.patterns
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def category(self) -> OwaspCategory:
        return self._pack.category

    @property
    def boundaries(self) -> tuple[Boundary, ...]:
        return self._boundaries

    @property
    def pack(self) -> PatternPack:
        return self._pack

    def inspect(self, payload: Payload, ctx: Context) -> Iterable[Signal]:
        return self._iter(payload)

    def _iter(self, payload: Payload) -> Iterator[Signal]:
        text = payload.text
        if not text:
            return
        scan = ScanText(text, undo_disguises=self._normalize)
        for regex, pat in self._compiled:
            for hit in scan.finditer(regex, pat.needs):
                if pat.validator is not None and not pat.validator(hit.text):
                    continue
                metadata = {"attack_type": pat.attack_type, "pattern": pat.regex}
                if hit.encoding:
                    metadata.update(encoding=hit.encoding, decoded=hit.text)
                yield Signal(
                    detector=self._name,
                    category=self._pack.category,
                    severity=pat.severity,
                    confidence=pat.confidence,
                    message=pat.description,
                    span=hit.span,
                    matched_text=text[slice(*hit.span)],
                    metadata=metadata,
                )
