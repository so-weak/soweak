"""Declarative policy loader.

Load a :class:`~soweak.Policy` from a YAML or JSON file::

    from soweak.config import load_policy

    policy = load_policy("policy.yaml")

Schema (version 1)::

    version: 1
    rules:
      - name: prompt-injection
        boundary: input
        detectors:
          - type: prompt_injection
        enforcer:
          type: block
          min_severity: high

      - name: input-dlp
        boundary: input
        detectors:
          - type: input_dlp
        enforcer:
          type: redact
          min_severity: high
          placeholder: "[REDACTED]"

      - name: output-canary
        boundary: output
        detectors:
          - type: canary
            tokens: ["x7K2-PRODSEC-9F4E"]
        enforcer:
          type: block
          min_severity: critical

Each detector and enforcer ``type`` is resolved through a registry. Pass
``detector_registry=`` / ``enforcer_registry=`` to extend or override the
defaults with your own factories; :func:`from_spec` turns a constructor into one::

    load_policy("policy.yaml", detector_registry={"mine": from_spec(MyDetector)})

A key that isn't part of the schema is an error, so a typo can't silently turn a
rule off. ``description`` is allowed at the top level and on each rule.

YAML support requires ``pip install soweak[yaml]``. JSON works with no
extras.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar

from soweak.budget import RateLimitEnforcer
from soweak.core.detector import Detector
from soweak.core.enforcer import Enforcer
from soweak.core.policy import Policy, PolicyBuilder
from soweak.core.types import Boundary, OwaspCategory, Severity
from soweak.detectors import (
    CanaryDetector,
    PatternMatchDetector,
    input_dlp_detector,
    output_dlp_detector,
    output_html_detector,
    output_shell_detector,
    output_sql_detector,
    prompt_injection_detector,
    system_prompt_extraction_detector,
)
from soweak.detectors.patterns import Pattern, PatternPack
from soweak.egress import MarkdownLinkDetector, link_guard_enforcer
from soweak.enforcers import (
    BlockEnforcer,
    LogOnlyEnforcer,
    RedactEnforcer,
    ThresholdEnforcer,
    TransformEnforcer,
)
from soweak.flow import FlowDetector, ToolFlow
from soweak.grounding import CitationRequiredDetector, GroundingDetector
from soweak.limits import StepLimit, kill_switch_from_spec, tool_rules_from_spec
from soweak.output import URLAllowlist, html_sanitizer_enforcer
from soweak.rag import (
    IndirectInjectionDetector,
    ProvenanceDetector,
    RetrievalAnomalyDetector,
    TenantIsolationDetector,
)
from soweak.storage import WindowStore
from soweak.streaming import RepetitionDetector

_T = TypeVar("_T")

#: Type alias for the detector / enforcer factory protocol.
DetectorFactory = Callable[..., Detector]
EnforcerFactory = Callable[..., Enforcer]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _severity(value: str | Severity) -> Severity:
    if isinstance(value, Severity):
        return value
    try:
        return Severity[value.upper()]
    except (AttributeError, KeyError) as e:
        raise ValueError(
            f"invalid severity {value!r}; expected one of " f"{[s.label for s in Severity]}"
        ) from e


def from_spec(build: Callable[..., _T], lists: Iterable[str] = ()) -> Callable[..., _T]:
    """Turn a detector or enforcer constructor into a registry factory.

    Converts what YAML and JSON can express into what constructors expect:
    severities and boundaries by name, lists to tuples, and null to the
    constructor's default. ``lists`` names arguments that take several values,
    so that a single string means one value rather than its characters.
    """
    lists = frozenset(lists) | {"boundaries"}

    def factory(**spec: Any) -> _T:
        kwargs: dict[str, Any] = {}
        for key, value in spec.items():
            if value is None:
                continue
            if key in lists and isinstance(value, str):
                value = (value,)
            if key in ("severity", "min_severity"):
                value = _severity(value)
            elif key == "boundaries":
                value = tuple(Boundary(b) for b in value)
            elif isinstance(value, list):
                value = tuple(value)
            kwargs[key] = value
        return build(**kwargs)

    return factory


def _pattern_pack(spec: Any) -> PatternPack:
    """Build a :class:`PatternPack` from a mapping (for inline custom packs)."""
    if not isinstance(spec, Mapping):
        raise ValueError("pack must be a mapping")
    _reject_unknown_keys("pack", spec, _PACK_KEYS)
    category = OwaspCategory(spec.get("category", "LLM01"))
    patterns = spec.get("patterns")
    if not isinstance(patterns, (list, tuple)) or not patterns:
        raise ValueError("pack.patterns must be a non-empty list")
    normalize = spec.get("normalize", False)
    if not isinstance(normalize, bool):
        raise ValueError(f"pack.normalize must be true or false, got {normalize!r}")
    return PatternPack(
        name=spec.get("name", "custom"),
        category=category,
        patterns=tuple(_pattern(i, p) for i, p in enumerate(patterns)),
        version=str(spec.get("version", "1.0")),
        normalize=normalize,
    )


def _pattern(index: int, spec: Any) -> Pattern:
    if not isinstance(spec, Mapping):
        raise ValueError(f"patterns[{index}] must be a mapping")
    _reject_unknown_keys(f"patterns[{index}]", spec, _PATTERN_KEYS)
    if "regex" not in spec:
        raise ValueError(f"patterns[{index}] missing 'regex'")
    try:
        re.compile(spec["regex"])
    except (TypeError, re.error) as e:
        raise ValueError(f"patterns[{index}] invalid regex {spec['regex']!r}: {e}") from e
    return Pattern(
        regex=spec["regex"],
        severity=_severity(spec.get("severity", "medium")),
        description=spec.get("description", ""),
        confidence=float(spec.get("confidence", 0.85)),
        attack_type=spec.get("attack_type", ""),
    )


# ---------------------------------------------------------------------------
# Detector registry
# ---------------------------------------------------------------------------


def _make_pattern_match(*, pack: Mapping[str, Any], **kwargs: Any) -> PatternMatchDetector:
    return PatternMatchDetector(_pattern_pack(pack), **kwargs)


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def _allowlist(hosts: tuple[str, ...], schemes: tuple[str, ...]) -> URLAllowlist:
    for host in hosts:
        if "/" in host or host.count(":") == 1:  # it would never match anything
            raise ValueError(f"hosts takes names without scheme, port or path, got {host!r}")
    return URLAllowlist(schemes=frozenset(schemes), hosts=frozenset(hosts))


def _make_markdown_links(
    *,
    hosts: tuple[str, ...],
    schemes: tuple[str, ...] = ("https",),
    images_only: bool = False,
    **kwargs: Any,
) -> MarkdownLinkDetector:
    return MarkdownLinkDetector(
        _allowlist(hosts, schemes), images_only=_flag("images_only", images_only), **kwargs
    )


def _tool_flow(name: str, spec: Any) -> ToolFlow:
    if not isinstance(spec, Mapping):
        raise ValueError(f"{name} must be a mapping")
    _reject_unknown_keys(name, spec, _TOOL_KEYS)
    return ToolFlow(
        sends_out=_flag(f"{name}.sends_out", spec.get("sends_out", True)),
        trusted_args=spec.get("trusted_args", ()),
    )


def _make_flow(*, tools: Mapping[str, Any], unknown: Any = None, **kwargs: Any) -> FlowDetector:
    if not isinstance(tools, Mapping):
        raise ValueError("tools must map tool names to what they do")
    if unknown is not None:
        kwargs["unknown"] = _tool_flow("unknown", unknown)
    return FlowDetector(
        {name: _tool_flow(f"tools.{name}", t) for name, t in tools.items()}, **kwargs
    )


#: Default mapping from string ``type`` to detector factory. Each factory
#: accepts only keyword arguments matched from the YAML/JSON spec.
DEFAULT_DETECTOR_REGISTRY: dict[str, DetectorFactory] = {
    # Input (LLM01 / LLM02 / LLM07)
    "prompt_injection": from_spec(prompt_injection_detector),
    "input_dlp": from_spec(input_dlp_detector),
    "system_prompt_extraction": from_spec(system_prompt_extraction_detector),
    # Output (LLM02 output / LLM05 / LLM07)
    "output_dlp": from_spec(output_dlp_detector),
    "output_html": from_spec(output_html_detector),
    "output_sql": from_spec(output_sql_detector),
    "output_shell": from_spec(output_shell_detector),
    "canary": from_spec(CanaryDetector, lists=["tokens"]),
    # RAG (LLM08)
    "indirect_injection": from_spec(IndirectInjectionDetector),
    "tenant_isolation": from_spec(TenantIsolationDetector),
    "provenance": from_spec(ProvenanceDetector, lists=["required_keys"]),
    "retrieval_anomaly": from_spec(RetrievalAnomalyDetector),
    # Grounding (LLM09)
    "citation_required": from_spec(CitationRequiredDetector),
    "grounding": from_spec(GroundingDetector, lists=["retrieval_keys"]),
    # Streaming (LLM10)
    "repetition": from_spec(RepetitionDetector),
    # Links and images in output (LLM05)
    "markdown_links": from_spec(_make_markdown_links, lists=["hosts", "schemes"]),
    # Tool calls (LLM06)
    "flow": from_spec(_make_flow),
    "tool_rules": from_spec(tool_rules_from_spec),
    # Generic
    "pattern_match": from_spec(_make_pattern_match),
}


# ---------------------------------------------------------------------------
# Enforcer registry
# ---------------------------------------------------------------------------


def _make_threshold(**kwargs: Any) -> ThresholdEnforcer:
    for key in ("block_at", "warn_at"):
        if key in kwargs:
            kwargs[key] = float(kwargs[key])
    return ThresholdEnforcer(**kwargs)


def _make_link_guard(
    *,
    hosts: tuple[str, ...],
    schemes: tuple[str, ...] = ("https",),
    images_only: bool = False,
    **kwargs: Any,
) -> TransformEnforcer:
    return link_guard_enforcer(
        _allowlist(hosts, schemes), images_only=_flag("images_only", images_only), **kwargs
    )


def _make_rate_limit(*, store: WindowStore | None = None, **kwargs: Any) -> RateLimitEnforcer:
    if store is not None and not isinstance(store, WindowStore):
        raise ValueError(
            "store must be a WindowStore object; to use one from a policy file, "
            "register your own factory with enforcer_registry="
        )
    return RateLimitEnforcer(store=store, **kwargs)


DEFAULT_ENFORCER_REGISTRY: dict[str, EnforcerFactory] = {
    "block": from_spec(BlockEnforcer),
    "redact": from_spec(RedactEnforcer),
    "log_only": from_spec(LogOnlyEnforcer),
    "threshold": from_spec(_make_threshold),
    "html_sanitizer": from_spec(html_sanitizer_enforcer, lists=["allowed_tags"]),
    "link_guard": from_spec(_make_link_guard, lists=["hosts", "schemes"]),
    "rate_limit": from_spec(_make_rate_limit),
    "step_limit": from_spec(StepLimit),
    "kill_switch": from_spec(kill_switch_from_spec),
}


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


SUPPORTED_VERSIONS: tuple[int, ...] = (1,)

_POLICY_KEYS = ("version", "description", "rules")
_RULE_KEYS = ("name", "description", "boundary", "detectors", "enforcer")
_PACK_KEYS = ("name", "description", "category", "version", "patterns", "normalize")
_TOOL_KEYS = ("sends_out", "trusted_args")
_PATTERN_KEYS = ("regex", "severity", "description", "confidence", "attack_type")


def _reject_unknown_keys(path: str, spec: Mapping[str, Any], known: tuple[str, ...]) -> None:
    for key in spec:
        if key not in known:
            close = difflib.get_close_matches(str(key), known, n=1)
            hint = f"did you mean {close[0]!r}?" if close else f"expected one of {list(known)}"
            raise ValueError(f"{path} has an unknown key {key!r}; {hint}")


def _build(path: str, factory: Callable[..., _T], spec: Mapping[str, Any]) -> _T:
    """Call ``factory`` with ``spec``; report its errors with the place in the file."""
    try:
        return factory(**{k: v for k, v in spec.items() if k != "type"})
    except (AttributeError, KeyError, TypeError, ValueError, re.error) as e:
        raise ValueError(f"{path} ({spec['type']!r}): {e}") from e


def build_policy(
    data: Mapping[str, Any],
    detector_registry: Mapping[str, DetectorFactory] | None = None,
    enforcer_registry: Mapping[str, EnforcerFactory] | None = None,
) -> Policy:
    """Build a :class:`Policy` from a plain-dict spec.

    The spec mirrors the YAML/JSON schema; use :func:`load_policy` to parse
    a file. Pass custom registries to add your own detector / enforcer
    types.
    """
    version = data.get("version", 1)
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported policy version {version!r}; supported: {SUPPORTED_VERSIONS}")

    det_reg: dict[str, DetectorFactory] = dict(DEFAULT_DETECTOR_REGISTRY)
    if detector_registry:
        det_reg.update(detector_registry)
    enf_reg: dict[str, EnforcerFactory] = dict(DEFAULT_ENFORCER_REGISTRY)
    if enforcer_registry:
        enf_reg.update(enforcer_registry)

    _reject_unknown_keys("policy", data, _POLICY_KEYS)
    builder = PolicyBuilder()
    rules = data.get("rules", [])
    if not isinstance(rules, list):
        raise ValueError("policy.rules must be a list")

    for i, raw in enumerate(rules):
        if not isinstance(raw, Mapping):
            raise ValueError(f"rules[{i}] must be a mapping, got {type(raw).__name__}")
        _reject_unknown_keys(f"rules[{i}]", raw, _RULE_KEYS)
        name = raw.get("name", f"rule-{i}")
        boundary_str = raw.get("boundary")
        if not boundary_str:
            raise ValueError(f"rules[{i}] missing 'boundary'")
        try:
            boundary = Boundary(boundary_str)
        except ValueError as e:
            raise ValueError(
                f"rules[{i}] invalid boundary {boundary_str!r}; expected one of "
                f"{[b.value for b in Boundary]}"
            ) from e

        detector_specs = raw.get("detectors", [])
        if not isinstance(detector_specs, list):
            raise ValueError(f"rules[{i}].detectors must be a list")
        detectors: list[Detector] = []
        for j, spec in enumerate(detector_specs):
            if not isinstance(spec, Mapping):
                raise ValueError(f"rules[{i}].detectors[{j}] must be a mapping")
            d_type = spec.get("type")
            if not d_type:
                raise ValueError(f"rules[{i}].detectors[{j}] missing 'type'")
            factory = det_reg.get(d_type)
            if factory is None:
                raise ValueError(
                    f"rules[{i}].detectors[{j}] unknown type {d_type!r}; "
                    f"registered: {sorted(det_reg)}"
                )
            detectors.append(_build(f"rules[{i}].detectors[{j}]", factory, spec))

        enf_spec = raw.get("enforcer")
        if not enf_spec or not isinstance(enf_spec, Mapping):
            raise ValueError(f"rules[{i}].enforcer must be a mapping")
        e_type = enf_spec.get("type")
        if not e_type:
            raise ValueError(f"rules[{i}].enforcer missing 'type'")
        e_factory = enf_reg.get(e_type)
        if e_factory is None:
            raise ValueError(
                f"rules[{i}].enforcer unknown type {e_type!r}; " f"registered: {sorted(enf_reg)}"
            )
        enforcer = _build(f"rules[{i}].enforcer", e_factory, enf_spec)

        clause = {
            Boundary.INPUT: builder.on_input,
            Boundary.RETRIEVAL: builder.on_retrieval,
            Boundary.TOOL_CALL: builder.on_tool_call,
            Boundary.OUTPUT: builder.on_output,
            Boundary.STREAM: builder.on_stream,
        }[boundary](name)
        if detectors:
            clause = clause.detect(*detectors)
        clause.enforce(enforcer)

    return builder.build()


def _no_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON and YAML parsers keep the last of two equal keys, and with it only
    one of two ``rules:`` sections."""
    data = dict(pairs)
    if len(data) < len(pairs):
        names = [key for key, _ in pairs]
        repeated = next(key for key in names if names.count(key) > 1)
        raise ValueError(f"key {repeated!r} is there twice")
    return data


def _load_yaml(yaml: Any, text: str) -> Any:
    seen: set[int] = set()  # an alias is the same node again

    def check(node: Any) -> None:
        if id(node) in seen or isinstance(node, yaml.ScalarNode) or node is None:
            return
        seen.add(id(node))
        if isinstance(node, yaml.MappingNode):
            keys: set[Any] = set()
            for key, value in node.value:
                name = (key.tag, key.value) if isinstance(key, yaml.ScalarNode) else id(key)
                if name in keys:
                    line = key.start_mark.line + 1
                    raise ValueError(f"line {line}: key {key.value!r} is there twice")
                keys.add(name)
                check(value)
        else:
            for item in node.value:
                check(item)

    check(yaml.compose(text, Loader=yaml.SafeLoader))
    return yaml.safe_load(text)


def load_policy(
    path: str | Path,
    format: str | None = None,
    detector_registry: Mapping[str, DetectorFactory] | None = None,
    enforcer_registry: Mapping[str, EnforcerFactory] | None = None,
) -> Policy:
    """Load a Policy from a YAML or JSON file.

    The file format is auto-detected from the suffix (``.yaml`` / ``.yml``
    → YAML, anything else → JSON). YAML support requires
    ``pip install soweak[yaml]``.
    """
    p = Path(path)
    if format is None:
        fmt = "yaml" if p.suffix.lower() in (".yaml", ".yml") else "json"
    else:
        fmt = format.lower()
    text = p.read_text(encoding="utf-8")
    if fmt == "yaml":
        try:
            import yaml  # type: ignore[import-not-found,import-untyped]
        except ImportError as e:  # pragma: no cover - optional dep
            raise ImportError("YAML policy support requires `pip install soweak[yaml]`.") from e
        data = _load_yaml(yaml, text)
    elif fmt == "json":
        data = json.loads(text, object_pairs_hook=_no_repeated_keys)
    else:
        raise ValueError(f"unsupported policy format: {fmt!r}")
    if not isinstance(data, Mapping):
        raise ValueError(f"policy file root must be a mapping, got {type(data).__name__}")
    return build_policy(data, detector_registry, enforcer_registry)


__all__ = [
    "DEFAULT_DETECTOR_REGISTRY",
    "DEFAULT_ENFORCER_REGISTRY",
    "DetectorFactory",
    "EnforcerFactory",
    "SUPPORTED_VERSIONS",
    "build_policy",
    "from_spec",
    "load_policy",
]
