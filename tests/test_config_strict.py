"""Policy files: spec values are coerced, mistakes are reported with their path."""

from __future__ import annotations

from typing import Any

import pytest

from soweak import (
    Action,
    Context,
    InMemoryWindowStore,
    Pipeline,
    Severity,
    build_policy,
)
from soweak.config import (
    DEFAULT_DETECTOR_REGISTRY,
    DEFAULT_ENFORCER_REGISTRY,
    from_spec,
)


def _rule(
    detector: dict[str, Any] | None = None,
    enforcer: dict[str, Any] | None = None,
    boundary: str = "output",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "boundary": boundary,
        "detectors": [detector] if detector else [],
        "enforcer": enforcer or {"type": "block"},
        **extra,
    }


def _build(*args: Any, **kwargs: Any) -> Pipeline:
    return Pipeline(build_policy({"rules": [_rule(*args, **kwargs)]}))


# ---------------- values ----------------


def test_canary_token_string_is_one_token():
    pipeline = _build({"type": "canary", "tokens": "abc"})
    assert pipeline.check_output("a clean reply").action is Action.ALLOW
    assert pipeline.check_output("leaked abc").blocked


def test_canary_severity_is_coerced():
    pipeline = _build({"type": "canary", "tokens": ["X1"], "severity": "medium"})
    decision = pipeline.check_output("leaked X1")
    assert decision.signals[0].severity is Severity.MEDIUM
    assert decision.action is Action.WARN


def test_null_means_the_default():
    pipeline = _build(
        {"type": "canary", "tokens": ["X1"], "severity": None},
        {"type": "block", "min_severity": None},
    )
    assert pipeline.check_output("leaked X1").blocked


def test_boundaries_are_coerced():
    policy = build_policy(
        {"rules": [_rule({"type": "repetition", "boundaries": ["stream"], "unit_sizes": [3]})]}
    )
    detector = policy.rules[0].detectors[0]
    assert [b.value for b in detector.boundaries] == ["stream"]


def test_quoted_thresholds_are_numbers():
    pipeline = _build(enforcer={"type": "threshold", "block_at": "1.0", "warn_at": "0.5"})
    assert pipeline.check_output("x").action is Action.ALLOW


# ---------------- factory errors name the rule ----------------


@pytest.mark.parametrize(
    ("detector", "message"),
    [
        ({"type": "canary", "tokens": []}, "at least one"),
        ({"type": "canary", "tokens": ["X"], "severity": "panic"}, "invalid severity"),
        ({"type": "canary", "tokens": ["X"], "severity": 3}, "invalid severity"),
        ({"type": "pattern_match", "pack": {"patterns": [{"regex": "("}]}}, r"patterns\[0\].*'\('"),
        ({"type": "pattern_match", "pack": {"patterns": [{}]}}, r"patterns\[0\] missing 'regex'"),
        (
            {"type": "pattern_match", "pack": {"patterns": ["x"]}},
            r"patterns\[0\] must be a mapping",
        ),
        ({"type": "pattern_match", "pack": "x"}, "pack must be a mapping"),
        ({"type": "pattern_match", "pack": {"category": "LLM99"}}, "LLM99"),
        ({"type": "citation_required", "citation_regex": "("}, "citation_required"),
        ({"type": "prompt_injection", "colour": "red"}, "colour"),
        ({"type": "repetition", "boundaries": ["nowhere"]}, "nowhere"),
    ],
)
def test_detector_errors_are_value_errors_with_a_path(detector, message):
    with pytest.raises(ValueError, match=message) as exc:
        _build(detector)
    assert str(exc.value).startswith(f"rules[0].detectors[0] ({detector['type']!r}): ")


@pytest.mark.parametrize(
    "enforcer",
    [
        {"type": "block", "min_severity": 3},
        {"type": "threshold", "block_at": "lots"},
        {"type": "threshold", "block_at": 0.1, "warn_at": 0.5},
        {"type": "rate_limit"},
        {"type": "rate_limit", "requests_per_minute": 0},
        {"type": "rate_limit", "requests_per_minute": 5, "scope_attr": "usr_id"},
        {"type": "rate_limit", "requests_per_minute": 5, "store": "/var/rl.db"},
    ],
)
def test_enforcer_errors_are_value_errors_with_a_path(enforcer):
    with pytest.raises(ValueError) as exc:
        _build(enforcer=enforcer)
    assert str(exc.value).startswith(f"rules[0].enforcer ({enforcer['type']!r}): ")


# ---------------- unknown keys ----------------


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"rule": []}, "'rule'.*did you mean 'rules'"),
        (
            {"rules": [{**_rule(), "detector": []}]},
            r"rules\[0\].*'detector'.*did you mean 'detectors'",
        ),
        ({"rules": [{**_rule(), "enabled": False}]}, r"rules\[0\].*'enabled'"),
    ],
)
def test_unknown_keys_are_rejected(spec, message):
    """``detector:`` for ``detectors:`` used to load as a rule that allows everything."""
    with pytest.raises(ValueError, match=message):
        build_policy(spec)


def test_description_is_allowed():
    build_policy({"description": "ours", "rules": [_rule(description="why")]})


# ---------------- registry ----------------


def test_html_sanitizer_from_a_spec():
    pipeline = _build(
        enforcer={
            "type": "html_sanitizer",
            "allowed_tags": ["b", "a"],
            "allowed_attrs": {"a": ["href"]},
        }
    )
    decision = pipeline.check_output('<b>x</b><i>y</i><a href="https://e.com" title="t">z</a>')
    assert decision.payload.text == '<b>x</b>y<a href="https://e.com">z</a>'


def test_rate_limit_from_a_spec():
    pipeline = _build(enforcer={"type": "rate_limit", "requests_per_minute": 1})
    ctx = Context(user_id="u")
    assert not pipeline.check_output("x", ctx).blocked
    assert pipeline.check_output("x", ctx).blocked


def test_rate_limit_accepts_a_store_object():
    store = InMemoryWindowStore()
    pipeline = _build(enforcer={"type": "rate_limit", "requests_per_minute": 1, "store": store})
    pipeline.check_output("x", Context(user_id="u"))
    assert store.count("u", 0.0, 60.0) == 1


def test_new_types_are_registered():
    assert {"html_sanitizer", "rate_limit"} <= set(DEFAULT_ENFORCER_REGISTRY)


def test_from_spec_adapts_any_constructor():
    """What it takes to register a detector or enforcer: one line each."""
    from soweak.detectors import CanaryDetector
    from soweak.enforcers import RedactEnforcer

    policy = build_policy(
        {
            "rules": [
                _rule(
                    {"type": "leak", "tokens": ["X1"], "severity": "low"},
                    {"type": "mask", "min_severity": "low"},
                )
            ]
        },
        detector_registry={"leak": from_spec(CanaryDetector)},
        enforcer_registry={"mask": from_spec(RedactEnforcer)},
    )
    assert Pipeline(policy).check_output("X1").payload.text == "[REDACTED]"
    assert "leak" not in DEFAULT_DETECTOR_REGISTRY
