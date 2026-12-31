"""Dependencies that a model invented, or that imitate a popular package."""

from __future__ import annotations

import datetime
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from soweak import Severity
from soweak import packages as module
from soweak.packages import PackageFinding, audit_packages, check_packages


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


def requirements(tmp_path: Path, text: str, **options: Any) -> list[PackageFinding]:
    path = tmp_path / "requirements.txt"
    path.write_text(text, encoding="utf-8")
    return check_packages(tmp_path, **options)


def pyproject(tmp_path: Path, text: str) -> list[PackageFinding]:
    pytest.importorskip("tomllib" if module._toml() is None else module._toml().__name__)
    (tmp_path / "pyproject.toml").write_text(text, encoding="utf-8")
    return check_packages(tmp_path)


def package_json(tmp_path: Path, data: Any, **options: Any) -> list[PackageFinding]:
    text = data if isinstance(data, str) else json.dumps(data, indent=2)
    (tmp_path / "package.json").write_text(text, encoding="utf-8")
    return check_packages(tmp_path, **options)


def found(findings: list[PackageFinding], at_least: Severity = Severity.LOW) -> list[tuple]:
    return sorted((f.line, f.package, f.code) for f in findings if f.severity >= at_least)


# --- requirements files ------------------------------------------------------


def test_ordinary_requirements_pass(tmp_path: Path) -> None:
    text = """\
# comment
requests==2.32.3  # pinned
Flask[async]==3.0.0 ; python_version >= "3.10"
PyYAML === 6.0.1
numpy ==1.26.4 \\
    --hash=sha256:abc \\
    --hash=sha256:def
python_dateutil==2.9.0
psycopg==3.1
beautifulsoup4 (==4.12)
./local/package
-e .
--no-binary :all:
"""
    assert requirements(tmp_path, "\ufeff" + text) == []


@pytest.mark.parametrize(
    ("name", "popular"),
    [
        ("reqeusts", "requests"),
        ("requets", "requests"),
        ("requestss", "requests"),
        ("reque5ts", "requests"),
        ("Reqests", "requests"),
        ("python-datutil", "python-dateutil"),
        ("scikitlearn", "scikit-learn"),
        ("langchian", "langchain"),
        ("opena1", "openai"),
        ("anthropics", "anthropic"),
    ],
)
def test_one_edit_from_a_popular_name(tmp_path: Path, name: str, popular: str) -> None:
    (finding,) = requirements(tmp_path, f"flask==3.0.0\n\n{name}==1.0\n")
    assert (finding.file, finding.line, finding.package) == ("requirements.txt", 3, name)
    assert (finding.code, finding.severity) == ("misspelled-package", Severity.HIGH)
    assert repr(popular) in finding.message and finding.risks == ("ASI04", "MCP04")
    assert requirements(tmp_path, f"{name}==1.0", known=[name.upper()]) == []


def test_real_neighbours_of_popular_names_pass(tmp_path: Path) -> None:
    names = "psycopg cattrs pypdf2 boto scapy fastai faiss-gpu pymssql httpx2 markdown2 grequests"
    text = "".join(f"{name}==1.0\n" for name in names.split())
    assert requirements(tmp_path, text) == []


@pytest.mark.parametrize(
    "name", ["r\u0435quests", "\uff52equests", "reque\u200bsts", "numpy\u0301"]
)
def test_letters_that_look_alike(tmp_path: Path, name: str) -> None:
    (finding,) = requirements(tmp_path, f"{name}==1.0")
    assert (finding.code, finding.severity) == ("look-alike-name", Severity.HIGH)
    assert audit_packages(tmp_path)[0].isascii()


@pytest.mark.parametrize("version", ["", ">=2", "~=2.0", "==2.*", ">=2,<3", "!=2.1"])
def test_unpinned(tmp_path: Path, version: str) -> None:
    (finding,) = requirements(tmp_path, f"requests{version}")
    assert (finding.code, finding.severity) == ("unpinned-package", Severity.LOW)


SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.mark.parametrize(
    ("entry", "severity"),
    [
        ("tool @ https://example.com/tool.whl", Severity.MEDIUM),
        ("tool @ git+https://github.com/a/b@main", Severity.MEDIUM),
        (f"tool @ git+https://github.com/a/b@{SHA}", Severity.LOW),
        ("git+ssh://git@github.com/a/b.git", Severity.MEDIUM),
        ("-e git+https://github.com/a/b#egg=tool", Severity.MEDIUM),
        ("--editable=git+https://github.com/a/b", Severity.MEDIUM),
        ("https://example.com/tool.tar.gz", Severity.MEDIUM),
        ("https://example.com/tool.tar.gz#sha256=" + "a" * 64, Severity.LOW),
        ("https://example.com/tool.tar.gz --hash=sha256:" + "a" * 64, Severity.LOW),
        ("http://example.com/tool.tar.gz#sha256=" + "a" * 64, Severity.HIGH),
        ("-r https://example.com/requirements.txt", Severity.MEDIUM),
    ],
)
def test_direct_addresses(tmp_path: Path, entry: str, severity: Severity) -> None:
    (finding,) = requirements(tmp_path, entry)
    assert (finding.code, finding.severity) == ("direct-url", severity)


def test_an_address_is_not_shown(tmp_path: Path) -> None:
    findings = requirements(tmp_path, "tool @ https://bob:hunter2@example.com/tool.whl")
    assert "hunter2" not in repr(findings) + audit_packages(tmp_path, as_json=True)[0]


@pytest.mark.parametrize(
    "option",
    [
        "--extra-index-url https://x.example",
        "-i https://x.example",
        "--find-links=https://x.example",
    ],
)
def test_another_index(tmp_path: Path, option: str) -> None:
    (finding,) = requirements(tmp_path, option)
    assert (finding.code, finding.severity) == ("other-index", Severity.MEDIUM)


def test_included_files(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "deps").mkdir(parents=True)
    (tmp_path / "outside.txt").write_text("reqeusts==1.0")
    (root / "deps" / "base.txt").write_text("reqeusts==1.0\n-r ../requirements.txt\n")
    text = "-r deps/base.txt\n-cdeps/base.txt\n-r ../outside.txt\n-r missing.txt\n"
    findings = requirements(root, text)
    assert sorted((f.file, f.line, f.code) for f in findings) == [
        ("deps/base.txt", 1, "misspelled-package"),
        ("requirements.txt", 3, "not-checked"),
        ("requirements.txt", 4, "not-checked"),
    ]


def test_an_entry_that_cannot_be_read_is_reported(tmp_path: Path) -> None:
    for entry in ("== 1.0", "a b", "x/y==1", "foo=1.0=py39", "${NAME}==1.0", "a:b", "a==1 b"):
        assert [f.code for f in requirements(tmp_path, entry)] == ["not-checked"], entry


# --- pyproject.toml ----------------------------------------------------------


def test_pyproject(tmp_path: Path) -> None:
    text = """\
[build-system]
requires = ["setuptools==70.0"]
[project]
dependencies = [
  "requests==2.32.3",
  "reqeusts==1.0",
  "tool @ https://example.com/tool.whl",
]
[project.optional-dependencies]
dev = ["pytset==8.0"]
[dependency-groups]
lint = ["ruff==0.5", {include-group = "test"}, "blackk==24.0"]
[tool.poetry.dependencies]
python = "^3.10"
numpyy = "1.26.4"
pandas = {version = "2.2.0", extras = ["all"]}
other = {git = "https://github.com/a/b", branch = "main"}
local = {path = "../local"}
[tool.poetry.group.dev.dependencies]
flaskk = [{version = "==3.0.0"}]
[tool.uv.sources]
thing = {git = "https://github.com/a/b"}
[tool.hatch.envs.test]
dependencies = ["langchian==1.0"]
"""
    assert found(pyproject(tmp_path, text)) == [
        (6, "reqeusts", "misspelled-package"),
        (7, "tool", "direct-url"),
        (10, "pytset", "misspelled-package"),
        (12, "blackk", "misspelled-package"),
        (15, "numpyy", "misspelled-package"),
        (17, "other", "direct-url"),
        (20, "flaskk", "misspelled-package"),
        (22, "thing", "direct-url"),
        (24, "langchian", "misspelled-package"),
    ]


def test_what_is_the_same_is_reported_once(tmp_path: Path) -> None:
    extras = '[project.optional-dependencies]\na = ["six>=1"]\nall = [\n  "six>=1",\n]\n'
    (finding,) = pyproject(tmp_path, extras)
    assert (finding.code, finding.package, finding.line) == ("unpinned-package", "six", 2)
    (tmp_path / "pyproject.toml").unlink()
    text = '{"dependencies": {"a": "http://x.example/a"}, "devDependencies": {"a": "a/b"}}'
    (tmp_path / "package.json").write_text(text)
    assert [f.severity for f in check_packages(tmp_path)] == [Severity.HIGH, Severity.MEDIUM]


def test_pyproject_that_leaves_something_out(tmp_path: Path) -> None:
    (finding,) = pyproject(tmp_path, '[project]\ndynamic = ["dependencies", "version"]')
    assert (finding.code, finding.severity) == ("not-checked", Severity.LOW)
    for text in (
        "[project",
        "[project]\ndependencies = 5",
        "project = 1",
        "[project]\ndependencies=[1]",
    ):
        (finding,) = pyproject(tmp_path, text)
        assert (finding.code, finding.severity) == ("not-checked", Severity.HIGH)


def test_pyproject_without_a_toml_reader_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "_toml", lambda: None)
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["requests==1"]')
    (finding,) = check_packages(tmp_path)
    assert (finding.code, finding.severity) == ("not-checked", Severity.HIGH)
    assert "3.11" in finding.message


# --- package.json ------------------------------------------------------------


def test_package_json(tmp_path: Path) -> None:
    data = {
        "name": "expres",  # not a dependency
        "dependencies": {
            "express": "4.19.2",
            "expres": "4.19.2",
            "@types/nod": "22.0.0",
            "react": "^18.0.0",
            "local": "file:../local",
            "shared": "workspace:*",
            "fork": "user/repo",
            "tgz": "https://example.com/a.tgz",
            "fixed": f"github:a/b#{SHA}",
            "alias": "npm:lodahs@4.17.21",
            "plain": "git://github.com/a/b",
        },
        "devDependencies": {"typescript": "latest"},
        "peerDependencies": {"react": ">=17", "raect": ">=17"},
        "overrides": {"foo": {"axois": "1.0.0"}, "chalk@4": "5.3.0"},
    }
    findings = package_json(tmp_path, data)
    assert {(f.package, f.code, f.severity.label) for f in findings} == {
        ("expres", "misspelled-package", "high"),
        ("@types/nod", "misspelled-package", "high"),
        ("react", "unpinned-package", "low"),
        ("fork", "direct-url", "medium"),
        ("tgz", "direct-url", "medium"),
        ("fixed", "direct-url", "low"),
        ("lodahs", "misspelled-package", "high"),
        ("plain", "direct-url", "high"),
        ("typescript", "unpinned-package", "low"),
        ("raect", "misspelled-package", "high"),
        ("axois", "misspelled-package", "high"),
    }
    lines = (tmp_path / "package.json").read_text().splitlines()
    assert all(f.package.strip("@") in lines[f.line - 1] for f in findings)


@pytest.mark.parametrize(
    "text",
    ["{", "[]", '{"dependencies": []}', '{"dependencies": {"a": 1}}', '{"dependencies": null}'],
)
def test_a_package_json_that_cannot_be_checked(tmp_path: Path, text: str) -> None:
    assert [f.code for f in package_json(tmp_path, text)] == ["not-checked"]


# --- online ------------------------------------------------------------------


class Registry:
    """Answers like PyPI and npm, and remembers what it was asked."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.asked: list[str] = []

    def __call__(self, url: str) -> tuple[int, bytes]:
        self.asked.append(url)
        answer = self.answers.get(url, 404)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return answer, b""
        return 200, answer if isinstance(answer, bytes) else json.dumps(answer).encode()


def days_ago(days: int) -> str:
    then = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    return then.isoformat().replace("+00:00", "Z")


def pypi(*days: int, **more: Any) -> dict[str, Any]:
    return {"files": [{"upload-time": days_ago(d)} for d in days], **more}


def test_offline_by_default(tmp_path: Path) -> None:
    registry = Registry({})
    assert requirements(tmp_path, "invented==1.0", fetch=registry) == [] == registry.asked


def test_online_pypi(tmp_path: Path) -> None:
    registry = Registry(
        {
            "https://pypi.org/simple/old-tool/": pypi(2, 900),
            "https://pypi.org/simple/fresh/": pypi(1, 3),
            "https://pypi.org/simple/empty/": pypi(),
            "https://pypi.org/simple/bad/": pypi(
                900, **{"project-status": {"status": "quarantined"}}
            ),
            "https://pypi.org/simple/down/": 503,
            "https://pypi.org/simple/broken/": b"<html>log in to the wifi",
            "https://pypi.org/simple/odd/": {"files": [{}]},
        }
    )
    text = "requests==1\nOld_Tool==1\nold.tool==1\nfresh==1\nempty==1\nbad==1\nown==1\n"
    text += "down==1\nbroken==1\ninvented==1\nodd==1\n"
    findings = requirements(tmp_path, text, online=True, known=["own"], fetch=registry)
    assert {(f.package, f.code) for f in findings} == {
        ("fresh", "new-package"),
        ("empty", "withdrawn-package"),
        ("bad", "withdrawn-package"),
        ("down", "lookup-failed"),
        ("broken", "lookup-failed"),
        ("odd", "lookup-failed"),
        ("invented", "unknown-package"),
    }
    assert all(f.severity >= Severity.HIGH for f in findings)
    assert len(registry.asked) == 8  # each name once; not the popular one, not your own
    assert requirements(tmp_path, "fresh==1", online=True, min_age_days=2, fetch=registry) == []


def test_online_npm(tmp_path: Path) -> None:
    registry = Registry(
        {
            "https://registry.npmjs.org/old": {"time": {"created": days_ago(900)}},
            "https://registry.npmjs.org/@me%2Ftool": {"time": {"created": days_ago(2)}},
            "https://registry.npmjs.org/gone": {
                "time": {"created": days_ago(900), "unpublished": {}}
            },
            "https://registry.npmjs.org/held": {
                "time": {"created": days_ago(900)},
                "dist-tags": {"latest": "0.0.1-security"},
            },
        }
    )
    names = ("old", "@me/tool", "gone", "held", "invented", "express")
    data = {"dependencies": dict.fromkeys(names, "1.0.0")}
    findings = package_json(tmp_path, data, online=True, fetch=registry)
    assert {(f.package, f.code) for f in findings} == {
        ("@me/tool", "new-package"),
        ("gone", "withdrawn-package"),
        ("held", "withdrawn-package"),
        ("invented", "unknown-package"),
    }


def test_network_failure_is_a_finding(tmp_path: Path) -> None:
    class Down(Registry):
        def __call__(self, url: str) -> tuple[int, bytes]:
            super().__call__(url)
            raise urllib.error.URLError("no route")

    registry = Down({})
    text = "".join(f"package-{i}==1.0\n" for i in range(50))
    findings = requirements(tmp_path, text, online=True, fetch=registry)
    assert [f.code for f in findings] == ["lookup-failed"] * 50
    assert len(registry.asked) == 3  # then it gives up, and says so for the rest
    assert audit_packages(tmp_path, online=True, fetch=registry)[1] == 1


def test_a_name_that_no_registry_allows_is_not_sent(tmp_path: Path) -> None:
    registry = Registry({})
    data = {"dependencies": {"../../secret": "1.0.0", "a?b=c": "1.0.0", "r\u0435act": "1.0.0"}}
    findings = package_json(tmp_path, data, online=True, fetch=registry)
    assert {f.code for f in findings} == {"not-checked", "look-alike-name"}
    assert registry.asked == []


def test_what_is_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[urllib.request.Request] = []

    def urlopen(request: urllib.request.Request, timeout: float) -> Any:
        sent.append(request)
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    (finding,) = requirements(tmp_path, "invented==1.0", online=True)
    assert finding.code == "unknown-package"
    assert sent[0].full_url == "https://pypi.org/simple/invented/" and sent[0].data is None
    assert sent[0].get_header("User-agent") == "python-urllib"
    assert set(sent[0].headers) == {"User-agent", "Accept"}


# --- which files -------------------------------------------------------------


def test_files_and_folders(tmp_path: Path) -> None:
    for name in (
        "requirements-dev.txt",
        "requirements/prod.txt",
        "app/requirements.in",
        "node_modules/x/requirements.txt",
        "notes.txt",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("reqeusts==1.0")
    found_in = {f.file for f in check_packages(tmp_path)}
    assert found_in == {"requirements-dev.txt", "requirements/prod.txt", "app/requirements.in"}
    named = tmp_path / "notes.txt"
    assert [f.file for f in check_packages(named)] == [str(named)]
    assert {f.file for f in check_packages([named, tmp_path / "app"])} == {
        str(named),
        f"{tmp_path / 'app'}/requirements.in",
    }


def test_what_cannot_be_checked_raises_or_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        check_packages(tmp_path / "missing")
    with pytest.raises(ValueError, match="no requirements"):
        check_packages(tmp_path)
    (tmp_path / "Pipfile").write_text("")
    with pytest.raises(ValueError, match="Pipfile"):
        check_packages(tmp_path / "Pipfile")
    (tmp_path / "requirements.txt").write_bytes(b"\0\1\2")
    (finding,) = check_packages(tmp_path)
    assert (finding.code, finding.severity) == ("not-checked", Severity.HIGH)


def test_report(tmp_path: Path) -> None:
    requirements(tmp_path, "requests\nreqeusts==1.0\n")
    report, code = audit_packages(tmp_path)
    assert code == 1 and "[high] requirements.txt:2: " in report and "1 file checked" in report
    data = json.loads(audit_packages(tmp_path, as_json=True)[0])
    assert data["findings"][0]["package"] == "reqeusts" and data["ok"] is False
    assert audit_packages(tmp_path, known=["reqeusts"])[1] == 0


# --- time --------------------------------------------------------------------


def assert_linear(build: Callable[[int], Any], tmp_path: Path) -> None:
    def seconds(size: int) -> float:
        build(size)
        start = time.process_time()
        check_packages(tmp_path)
        return time.process_time() - start

    seconds(100)
    long = seconds(200_000)
    assert long < 1.0 or long < 8 * seconds(50_000)


@pytest.mark.parametrize(
    "unit", ["a", "a\n", "a==1 \\\n", " ", "#", "a[", "(", "a@", "-r x\n", "https://", "a;", "a "]
)
def test_time_is_linear(tmp_path: Path, unit: str) -> None:
    def build(size: int) -> None:
        text = unit * (size // len(unit))
        (tmp_path / "requirements.txt").write_text(text)
        names = {f"{unit.strip() or 'a'}{i}": unit for i in range(size // 40)}
        (tmp_path / "package.json").write_text(json.dumps({"dependencies": names}))

    assert_linear(build, tmp_path)
