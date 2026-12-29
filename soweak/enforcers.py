"""Built-in enforcers: Block, Redact, LogOnly, Threshold, Transform.

These are the action layer. They take signals from one or more detectors and
return a :class:`Decision` telling the pipeline whether to allow, warn,
redact, transform, require approval, or block.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from soweak.core.content import (
    CannotRewrite,
    document_text,
    iter_strings,
    join_documents,
    map_strings,
    render_tool_call,
    with_document_text,
)
from soweak.core.detector import Signal
from soweak.core.enforcer import Action, Decision, Enforcer
from soweak.core.types import Boundary, Context, Payload, Severity


def _max_severity(signals: list[Signal]) -> Severity | None:
    if not signals:
        return None
    return max(s.severity for s in signals)


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Union overlapping spans, sorted by start. Touching spans stay separate.

    Several patterns often match the same secret. Replacing overlapping spans
    one at a time shifts the offsets of the others and leaves part of the
    secret behind, so they have to be merged first.
    """
    merged: list[tuple[int, int]] = []
    for start, end in sorted(set(spans)):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


class BlockEnforcer(Enforcer):
    """Block when any signal meets or exceeds ``min_severity``.

    Below the threshold, allow with a WARN if any signal fired, ALLOW
    otherwise.
    """

    def __init__(
        self,
        min_severity: Severity = Severity.HIGH,
        name: str = "block",
    ) -> None:
        self._min_severity = min_severity
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def decide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        max_sev = _max_severity(signals)
        if max_sev is not None and max_sev >= self._min_severity:
            return Decision(
                action=Action.BLOCK,
                payload=payload,
                signals=list(signals),
                reason=(f"max severity {max_sev.label} " f">= {self._min_severity.label}"),
            )
        if signals:
            return Decision(Action.WARN, payload, list(signals))
        return Decision.allow(payload)


class RedactEnforcer(Enforcer):
    """Replace matched spans in the payload with a placeholder.

    Only signals with a ``span`` and severity ≥ ``min_severity`` are redacted.

    Retrieved documents and tool-call arguments are rewritten too: read them
    from ``decision.payload.raw``. If a match can't be mapped back to them (a
    card number passed as an ``int``, say) the decision is BLOCK, because
    reporting REDACT while the original value goes through would be a leak.
    """

    def __init__(
        self,
        placeholder: str = "[REDACTED]",
        min_severity: Severity = Severity.LOW,
        name: str = "redact",
    ) -> None:
        self._placeholder = placeholder
        self._min_severity = min_severity
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def decide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        eligible = [s for s in signals if s.span is not None and s.severity >= self._min_severity]
        if not eligible:
            return Decision(Action.WARN if signals else Action.ALLOW, payload, list(signals))

        redacted: Payload | None
        if payload.boundary is Boundary.RETRIEVAL and isinstance(payload.raw, list):
            what, redacted = "retrieved documents", self._redact_documents(payload, eligible)
        elif payload.boundary is Boundary.TOOL_CALL and isinstance(payload.raw, dict):
            what, redacted = "tool arguments", self._redact_arguments(payload, eligible)
        else:
            spans = [s.span for s in eligible if s.span is not None]
            what, redacted = "text", replace(payload, text=self._replace(payload.text, spans))
        if redacted is None:
            return Decision.block(payload, signals, reason=f"could not redact the {what}")
        return Decision.redact(redacted, signals, reason=f"redacted {len(eligible)} match(es)")

    def _replace(self, text: str, spans: list[tuple[int, int]]) -> str:
        # Back-to-front so earlier offsets stay valid.
        for start, end in reversed(_merge_spans(spans)):
            text = text[:start] + self._placeholder + text[end:]
        return text

    def _redact_documents(self, payload: Payload, signals: list[Signal]) -> Payload | None:
        texts = [document_text(d) for d in payload.raw]
        if "\n\n".join(texts) != payload.text:
            return None  # an earlier rule changed the text but not the documents
        spans: list[list[tuple[int, int]]] = [[] for _ in texts]
        for signal in signals:
            if signal.span is None:
                continue
            start, end = signal.span
            index = signal.metadata.get("doc_index")
            if index is not None:  # already relative to one document
                spans[index].append((start, end))
                continue
            offset = 0
            for i, text in enumerate(texts):
                lo, hi = max(start - offset, 0), min(end - offset, len(text))
                if lo < hi:
                    spans[i].append((lo, hi))
                offset += len(text) + 2
        try:
            documents = [
                with_document_text(doc, self._replace(text, doc_spans))
                for doc, text, doc_spans in zip(payload.raw, texts, spans, strict=True)
            ]
        except CannotRewrite:
            return None
        return replace(payload, text=join_documents(documents), raw=documents)

    def _redact_arguments(self, payload: Payload, signals: list[Signal]) -> Payload | None:
        # Spans refer to the rendered call, so match the arguments by value.
        values = {s.matched_text or payload.text[slice(*s.span)] for s in signals if s.span}
        original = payload.raw.get("arguments")
        strings = list(iter_strings(original))
        if any(not value or not any(value in text for text in strings) for value in values):
            return None

        def scrub(text: str) -> str:
            spans = [m.span() for v in values for m in re.finditer(re.escape(v), text)]
            return self._replace(text, spans)

        arguments = map_strings(original, scrub)
        text = render_tool_call(str(payload.raw.get("tool")), arguments)
        if any(value in text for value in values):
            return None
        return replace(payload, text=text, raw={**payload.raw, "arguments": arguments})


class LogOnlyEnforcer(Enforcer):
    """Never modifies the payload. WARN if any signal fired, ALLOW otherwise."""

    def __init__(self, name: str = "log-only") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def decide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        action = Action.WARN if signals else Action.ALLOW
        return Decision(action, payload, list(signals))


class ThresholdEnforcer(Enforcer):
    """Score = Σ(severity_weight × confidence). Block above ``block_at``,
    warn above ``warn_at``, otherwise allow.

    Useful when you want graceful escalation rather than a single severity
    cutoff.
    """

    def __init__(
        self,
        block_at: float = 1.0,
        warn_at: float = 0.5,
        name: str = "threshold",
    ) -> None:
        if block_at < warn_at:
            raise ValueError("block_at must be >= warn_at")
        self._block_at = block_at
        self._warn_at = warn_at
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def decide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        score = sum(s.severity.weight * s.confidence for s in signals)
        if score >= self._block_at:
            return Decision(
                Action.BLOCK,
                payload,
                list(signals),
                reason=f"score {score:.2f} >= block_at {self._block_at}",
                metadata={"score": score},
            )
        if score >= self._warn_at:
            return Decision(
                Action.WARN,
                payload,
                list(signals),
                reason=f"score {score:.2f} >= warn_at {self._warn_at}",
                metadata={"score": score},
            )
        return Decision(Action.ALLOW, payload, list(signals), metadata={"score": score})


class TransformEnforcer(Enforcer):
    """Apply a caller-supplied function to the payload text.

    For retrieved documents and tool calls it is applied to the text of each
    document and to every string argument; read them from
    ``decision.payload.raw``. BLOCK if a document can't be rewritten.
    """

    def __init__(
        self,
        transform: Callable[[str], str],
        name: str = "transform",
    ) -> None:
        self._transform = transform
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def decide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        if payload.boundary is Boundary.RETRIEVAL and isinstance(payload.raw, list):
            try:
                documents = [
                    with_document_text(d, self._transform(document_text(d))) for d in payload.raw
                ]
            except CannotRewrite as e:
                return Decision.block(payload, signals, reason=f"could not transform: {e}")
            new_payload = replace(payload, text=join_documents(documents), raw=documents)
        elif payload.boundary is Boundary.TOOL_CALL and isinstance(payload.raw, dict):
            arguments = map_strings(payload.raw.get("arguments"), self._transform)
            text = render_tool_call(str(payload.raw.get("tool")), arguments)
            new_payload = replace(payload, text=text, raw={**payload.raw, "arguments": arguments})
        else:
            new_payload = replace(payload, text=self._transform(payload.text))
        return Decision(
            Action.TRANSFORM,
            new_payload,
            list(signals),
            reason="payload transformed",
        )


__all__ = [
    "BlockEnforcer",
    "LogOnlyEnforcer",
    "RedactEnforcer",
    "ThresholdEnforcer",
    "TransformEnforcer",
]
