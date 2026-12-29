"""Tests for the core type machinery."""

from __future__ import annotations

from soweak import Boundary, Context, OwaspCategory, Payload, Severity


def test_severity_ordering() -> None:
    assert Severity.INFO < Severity.LOW < Severity.MEDIUM < Severity.HIGH < Severity.CRITICAL
    assert Severity.CRITICAL >= Severity.HIGH
    assert max(Severity.LOW, Severity.HIGH) == Severity.HIGH


def test_severity_weights() -> None:
    assert Severity.INFO.weight < Severity.CRITICAL.weight
    assert Severity.CRITICAL.weight == 1.0


def test_severity_label() -> None:
    assert Severity.HIGH.label == "high"
    assert Severity.CRITICAL.label == "critical"


def test_owasp_category_values() -> None:
    assert OwaspCategory.LLM01_PROMPT_INJECTION.value == "LLM01"
    assert OwaspCategory.LLM10_UNBOUNDED_CONSUMPTION.value == "LLM10"


def test_payload_defaults() -> None:
    p = Payload(Boundary.INPUT, text="hi")
    assert p.boundary is Boundary.INPUT
    assert p.text == "hi"
    assert p.raw is None
    assert p.metadata == {}


def test_context_request_id_unique() -> None:
    a, b = Context(), Context()
    assert a.request_id != b.request_id


def test_every_category_maps_to_the_2026_list() -> None:
    from soweak import OwaspCategory

    mapped = {c.value: c.id_2026 for c in OwaspCategory}
    assert mapped["LLM01"] == "LLM01:2026"
    assert mapped["LLM05"] == "LLM10:2026"  # improper output handling
    assert mapped["LLM06"] == "LLM03:2026"  # excessive agency
    assert mapped["LLM07"] == "LLM08:2026"  # system prompt leakage -> hidden context exposure
    assert sorted(mapped.values()) == [f"LLM{n:02d}:2026" for n in range(1, 11)]
