"""The catalogue of OWASP risks: complete, honest, and without names that don't exist."""

from __future__ import annotations

import importlib
import re

import pytest

import soweak
from soweak.cli import build_parser
from soweak.risks import RISKS, Coverage

#: Names from features that are written at the same time. A name in here is skipped
#: as long as it doesn't exist, and checked like the others once it does.
#: Remove the entry when the feature is there.
NOT_THERE_YET = {
    "KillSwitch",
    "KillSwitchEnforcer",
    "MemoryGuard",
    "MessageSigner",
    "MessageVerifier",
    "SafeFetcher",
    "StepLimit",
    "ToolRule",
    "ToolRuleDetector",
    "check_packages",
    "scan_project",
}

TITLES = {
    "LLM01": "Prompt Injection",
    "LLM02": "Sensitive Information Disclosure",
    "LLM03": "Supply Chain",
    "LLM04": "Data and Model Poisoning",
    "LLM05": "Improper Output Handling",
    "LLM06": "Excessive Agency",
    "LLM07": "System Prompt Leakage",
    "LLM08": "Vector and Embedding Weaknesses",
    "LLM09": "Misinformation",
    "LLM10": "Unbounded Consumption",
    "ASI01": "Agent Goal Hijack",
    "ASI02": "Tool Misuse and Exploitation",
    "ASI03": "Identity and Privilege Abuse",
    "ASI04": "Agentic Supply Chain Vulnerabilities",
    "ASI05": "Unexpected Code Execution (RCE)",
    "ASI06": "Memory & Context Poisoning",
    "ASI07": "Insecure Inter-Agent Communication",
    "ASI08": "Cascading Failures",
    "ASI09": "Human-Agent Trust Exploitation",
    "ASI10": "Rogue Agents",
    "MCP01": "Token Mismanagement & Secret Exposure",
    "MCP02": "Privilege Escalation via Scope Creep",
    "MCP03": "Tool Poisoning",
    "MCP04": "Software Supply Chain Attacks & Dependency Tampering",
    "MCP05": "Command Injection & Execution",
    "MCP06": "Intent Flow Subversion",
    "MCP07": "Insufficient Authentication & Authorization",
    "MCP08": "Lack of Audit and Telemetry",
    "MCP09": "Shadow MCP Servers",
    "MCP10": "Context Injection & Over-Sharing",
}


def exists(name: str) -> bool:
    """Whether ``name`` is in ``soweak``, or can be imported by its full path."""
    module, _, attribute = name.rpartition(".")
    try:
        return hasattr(importlib.import_module(module) if module else soweak, attribute)
    except ImportError:
        return False


def test_all_thirty_risks_are_there_with_their_official_titles():
    assert {risk_id: risk.title for risk_id, risk in RISKS.items()} == TITLES
    assert list(RISKS) == list(TITLES)
    assert all(risk.id == risk_id for risk_id, risk in RISKS.items())


def test_each_risk_names_its_list():
    lists = {risk_id[:3]: risk.list for risk_id, risk in RISKS.items()}
    assert lists == {
        "LLM": "OWASP Top 10 for LLM Applications 2025",
        "ASI": "OWASP Top 10 for Agentic Applications 2026",
        "MCP": "OWASP MCP Top 10 2025 (beta)",
    }


@pytest.mark.parametrize("risk", RISKS.values(), ids=lambda r: r.id)
def test_each_risk_is_described_in_whole_sentences(risk):
    for text in (risk.problem, risk.how, risk.your_job):
        assert text[0].isupper() or text.startswith("`soweak ")
        assert text.endswith(".")
        assert "  " not in text and "\n" not in text
    assert len(re.findall(r"[.!?](?:\s|$)", risk.problem)) == 1, "one sentence"


@pytest.mark.parametrize("name", sorted({f for r in RISKS.values() for f in r.features}))
def test_every_feature_exists(name):
    if name in NOT_THERE_YET and not exists(name):
        pytest.skip(f"{name} isn't there yet")
    assert exists(name)


@pytest.mark.parametrize("risk", RISKS.values(), ids=lambda r: r.id)
def test_names_in_the_text_are_listed_as_features(risk):
    """So that the test above sees them too."""
    code = r"\b(?:[A-Z][a-z]+[A-Z]\w+|[a-z]+_[a-z_]+)\b"
    known = {name.rpartition(".")[2] for name in risk.features} | {"tenant_id", "FlowSession"}
    assert set(re.findall(code, f"{risk.how} {risk.your_job}")) <= known


def test_commands_in_the_text_exist():
    text = " ".join(f"{r.how} {r.your_job}" for r in RISKS.values())
    for command in re.findall(r"`soweak ([a-z ]+)`", text):
        with pytest.raises(SystemExit) as stopped:
            build_parser().parse_args([*command.split(), "--help"])
        assert stopped.value.code == 0


def test_coverage_says_what_it_is():
    assert [c.value for c in Coverage] == ["soweak stops it", "soweak helps", "your job"]


def test_only_enforced_controls_count_as_stopping():
    """A new entry in here needs a control that holds whatever the text says, and a test of it."""
    stops = {r.id for r in RISKS.values() if r.coverage is Coverage.STOPS}
    assert stops == {"LLM06", "LLM10", "ASI02"}
    assert RISKS["LLM01"].coverage is RISKS["ASI01"].coverage is Coverage.HELPS


def test_the_catalogue_cannot_be_changed_by_accident():
    with pytest.raises(TypeError):
        RISKS["LLM01"] = RISKS["LLM02"]  # type: ignore[index]


def test_a_risk_as_json_data():
    assert RISKS["LLM06"].as_dict() == {
        "id": "LLM06",
        "title": "Excessive Agency",
        "list": "OWASP Top 10 for LLM Applications 2025",
        "problem": RISKS["LLM06"].problem,
        "coverage": "soweak stops it",
        "features": list(RISKS["LLM06"].features),
        "how": RISKS["LLM06"].how,
        "your_job": RISKS["LLM06"].your_job,
    }
