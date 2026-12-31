"""The AISVS report: complete, without names that don't exist, and without OWASP's text."""

from __future__ import annotations

import importlib
import json
import re

import pytest

import soweak
import soweak.cli
from soweak.aisvs import AISVS_VERSION, REQUIREMENTS, aisvs_report
from tests.test_risks import NOT_THERE_YET

#: The levels of the requirements 1, 2, 3 ... in each section of AISVS 1.01, read from the
#: published files. "-" is a number that isn't in use.
LEVELS = {
    "2.1": "11111223",
    "2.2": "1123",
    "5.1": "33",
    "5.2": "2222233",
    "5.3": "23",
    "6.1": "1122",
    "6.2": "122",
    "7.1": "112",
    "7.2": "223",
    "7.3": "1223",
    "7.4": "1123",
    "8.1": "122",
    "8.2": "12233",
    "8.3": "223",
    "9.1": "112",
    "9.2": "12222223333",
    "9.3": "112222232",
    "9.4": "2233",
    "9.5": "2222232",
    "9.6": "123",
    "10.1": "122",
    "10.2": "11122-1122",
    "10.3": "111232",
    "10.4": "111222232212212222122",
    "11.1": "111232",
    "11.2": "11223",
    "11.3": "12332",
    "11.4": "223",
    "12.1": "1222",
    "12.2": "122223",
    "12.3": "1223",
    "12.4": "222",
    "12.5": "1122",
}


def expected() -> dict[str, int]:
    return {
        f"{section}.{number}": int(level)
        for section, levels in LEVELS.items()
        for number, level in enumerate(levels, 1)
        if level != "-"
    }


def test_every_requirement_is_there_with_its_level():
    assert {r.id: r.level for r in REQUIREMENTS.values()} == expected()
    assert list(REQUIREMENTS) == list(expected())
    assert len(REQUIREMENTS) == 171


@pytest.mark.parametrize("requirement", REQUIREMENTS.values(), ids=REQUIREMENTS)
def test_what_is_claimed_has_a_feature_and_a_reason(requirement):
    if requirement.coverage == "not covered":
        assert (requirement.features, requirement.how) == ((), "")
        return
    assert requirement.coverage in ("provides", "helps")
    assert requirement.features
    assert requirement.how.endswith(".")
    assert len(requirement.how) <= 170
    assert "|" not in requirement.how


FEATURES = sorted({name for r in REQUIREMENTS.values() for name in r.features})


@pytest.mark.parametrize("name", FEATURES)
def test_every_feature_exists(name):
    module, _, attribute = name.rpartition(".")
    found = hasattr(importlib.import_module(module or "soweak"), attribute)
    if not found and name in NOT_THERE_YET:
        pytest.skip(f"{name} isn't there yet")
    assert found, f"{name} doesn't exist"


def test_code_in_the_text_names_something_real():
    known = {"versions=", "ttl", 'approval="human"', "forget", "read_resource"}
    for requirement in REQUIREMENTS.values():
        for code in re.findall(r"`([^`]+)`", requirement.how):
            assert code in known or hasattr(soweak, code) or code.startswith("soweak audit "), code


def test_few_things_are_called_provided():
    # Adding one here is a claim. Read the requirement in the standard first, all of it.
    provided = [r.id for r in REQUIREMENTS.values() if r.coverage == "provides"]
    assert " ".join(provided) == (
        "2.1.3 6.1.3 9.1.2 9.1.3 9.2.1 9.4.4 9.5.1 9.5.3 9.6.1 10.4.2 10.4.8 12.1.2 12.4.3"
    )


# --- the report --------------------------------------------------------------


def test_markdown_has_every_requirement_once():
    report = aisvs_report().replace(soweak.__version__, "")
    ids = re.findall(r"(?<![\d.])\d{1,2}\.\d{1,2}\.\d{1,2}(?![\d.]\d)", report)
    assert sorted(ids) == sorted(REQUIREMENTS)


def test_markdown_says_what_it_is():
    report = aisvs_report()
    assert report.startswith("# ")
    assert AISVS_VERSION == "1.01"
    assert "AISVS 1.01" in report
    assert "not a certification" in report
    assert "not what your application does" in report
    assert "CC BY-SA 4.0" in report
    assert "https://github.com/OWASP/AISVS" in report
    assert f"soweak {soweak.__version__}" in report
    for chapter in ("C1", "C3", "C4"):
        assert re.search(rf"\b{chapter}\b", report), f"{chapter} is left out without a word"


def test_markdown_tables_are_whole():
    rows = [line for line in aisvs_report().splitlines() if line.startswith("|")]
    assert rows
    assert {len(re.findall(r"(?<!\\)\|", row)) for row in rows} == {6}


@pytest.mark.parametrize("level", [1, 2, 3])
def test_a_level_includes_the_ones_below(level):
    wanted = [id for id, own in expected().items() if own <= level]
    report = json.loads(aisvs_report("json", level=level))
    assert [r["id"] for r in report["requirements"]] == wanted
    assert report["level"] == level
    assert sum(report["summary"].values()) == len(wanted)
    markdown = aisvs_report(level=level)
    assert all(re.search(rf"(?<![\d.]){re.escape(id)}(?![\d.])", markdown) for id in wanted)
    assert not [
        id
        for id in REQUIREMENTS.keys() - set(wanted)
        if re.search(rf"(?<![\d.]){re.escape(id)}(?![\d.])", markdown)
    ]


def test_json():
    report = json.loads(aisvs_report("json"))
    assert report["standard"] == "OWASP AISVS"
    assert report["version"] == "1.01"
    assert "not a certification" in report["note"]
    assert report["left_out"].keys() == {"C1", "C3", "C4"}
    by_id = {r["id"]: r for r in report["requirements"]}
    assert by_id["9.2.1"] == {
        "id": "9.2.1",
        "chapter": 9,
        "level": 1,
        "coverage": "provides",
        "features": ["guarded_tool"],
        "how": REQUIREMENTS["9.2.1"].how,
    }
    assert by_id["2.1.4"]["coverage"] == "not covered"


@pytest.mark.parametrize("level", [0, 4, "2", None, True, 2.0])
def test_a_level_that_does_not_exist(level):
    with pytest.raises(ValueError, match="level"):
        aisvs_report(level=level)


@pytest.mark.parametrize("format", ["html", "", None])
def test_a_format_that_does_not_exist(format):
    with pytest.raises(ValueError, match="format"):
        aisvs_report(format)


def test_the_list_cannot_be_changed():
    with pytest.raises(TypeError):
        REQUIREMENTS["1.1.1"] = REQUIREMENTS["2.1.1"]
    with pytest.raises(AttributeError):
        REQUIREMENTS["2.1.1"].coverage = "provides"


def test_the_report_prints_on_every_console():
    aisvs_report().encode("ascii")


def test_cli(capsys):
    if not hasattr(soweak.cli, "_cmd_aisvs"):
        pytest.skip("the command isn't there yet")
    assert soweak.cli.main(["aisvs", "--level", "1"]) == 0
    assert capsys.readouterr().out == aisvs_report(level=1) + "\n"
    assert soweak.cli.main(["aisvs", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["level"] == 3
    with pytest.raises(SystemExit):
        soweak.cli.main(["aisvs", "--level", "4"])
