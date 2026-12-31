"""ASI04: dependencies that a model invented, or that imitate a popular package.

A model that writes code also makes up package names. Somebody else can register
such a name, and wait. :func:`check_packages` reads ``requirements*.txt``,
``pyproject.toml`` and ``package.json`` and reports names that are one edit away
from a very popular one, names with letters that only look right, packages that
come from an address instead of a registry, and entries without an exact version.

Example::

    from soweak.packages import check_packages

    for finding in check_packages("."):
        print(finding.file, finding.line, finding.code, finding.message)

**Offline it can't tell whether a package exists.** With ``online=True`` it asks
PyPI or npm for each name: is there such a package, and since when? This sends the
names of your dependencies there, private ones too; list your own in ``known`` and
they aren't sent. A name that couldn't be looked up is a finding, not a pass.

What this does not do:

* It doesn't look into a package. A harmful package with a name of its own that
  has been there for a while passes, and so does a harmful version of a good one.
* It reads what you depend on directly: no lock files, no ``setup.py``,
  ``Pipfile`` or conda files, and nothing that a dependency brings along.
* Python 3.10 can't read TOML by itself. Without the ``tomli`` package a
  ``pyproject.toml`` is reported there as not checked.
"""

from __future__ import annotations

import datetime
import importlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from soweak.audit_tools import _normalized
from soweak.core.types import Severity
from soweak.normalize import normalize
from soweak.project import ProjectFinding, is_below, load_json, read_text, report, walk

# Popular names of five letters or more: many short ones differ in one letter
# only. Then real packages that are one edit away from one of these.
_POPULAR_PYTHON = """
aiohttp alembic anthropic asyncpg attrs azure-identity beautifulsoup4 black boto3 botocore celery
certifi chromadb click colorama coverage crewai cryptography datasets django djangorestframework
docker elasticsearch faiss-cpu fastapi fastmcp flask gitpython google-genai google-generativeai
gradio gunicorn httpx huggingface-hub instructor jinja2 joblib jsonschema jupyter keras langchain
langchain-community langchain-core langchain-openai langgraph langsmith litellm llama-index loguru
markdown matplotlib networkx notebook numpy ollama openai openai-agents opencv-python openpyxl
opentelemetry-api orjson packaging pandas paramiko pillow pinecone playwright poetry polars
pre-commit prometheus-client protobuf psutil psycopg2 psycopg2-binary pyarrow pydantic pydantic-ai
pydantic-settings pygments pyjwt pymongo pymupdf pymysql pypdf pyspark pytest pytest-asyncio
pytest-cov python-dateutil python-dotenv python-multipart pytorch-lightning pyyaml qdrant-client
redis regex requests safetensors scikit-learn scipy seaborn selenium sentence-transformers
sentencepiece sentry-sdk setuptools sqlalchemy sqlmodel starlette streamlit structlog tabulate
tenacity tensorflow tiktoken tokenizers torch torchvision tornado transformers typer
typing-extensions urllib3 uvicorn virtualenv weaviate-client websockets werkzeug xgboost
"""
_NEAR_PYTHON = """
boto cattrs crick dataset elasticsearch7 elasticsearch8 faiss-gpu fastai grequests gsutil httpx2
markdown2 ngboost psycopg psycopg-binary pyaml pymssql pymupdfb pypdf2 pypdf4 pyshark pytest-csv
scapy scipp torchx unicorn vyper willow
"""
_POPULAR_NPM = """
@anthropic-ai/sdk @angular/core @babel/core @langchain/core @modelcontextprotocol/sdk @nestjs/core
@openai/agents @prisma/client @supabase/supabase-js @tanstack/react-query @types/node @types/react
@typescript-eslint/parser @vitejs/plugin-react angular autoprefixer aws-sdk axios babel-core bcrypt
bluebird body-parser bootstrap chalk cheerio chokidar classnames commander concurrently
cookie-parser core-js cross-env dayjs debug dotenv electron esbuild eslint ethers execa express
fastify firebase framer-motion fs-extra graphql handlebars husky inquirer ioredis jquery
jsonwebtoken langchain lodash marked mocha moment mongodb mongoose multer mysql2 nodemailer nodemon
node-fetch openai passport playwright postcss prettier prisma puppeteer react react-dom
react-native react-redux react-router-dom redis redux rimraf rollup sequelize sharp socket.io
sqlite3 stripe styled-components supertest svelte tailwindcss three ts-jest ts-node tslib
typescript undici vitest webpack webpack-cli webpack-dev-server winston yargs zustand
"""
_NEAR_NPM = """
aws-cdk args crypt dargs enquirer expresso gaxios graphiql jslint mquery mysql preact sqlite tslint
ttypescript
"""

Fetch = Callable[[str], tuple[int, bytes]]
_MAX_ANSWER = 64_000_000  # npm sends every version there ever was


@dataclass(frozen=True)
class PackageFinding(ProjectFinding):
    """One problem with a dependency. ``package`` is its name, if it has one."""

    package: str = ""


class _Registry:
    """What is known about the names in PyPI or npm."""

    def __init__(self, title: str, popular: str, near: str, name: str, version: str) -> None:
        self.title = title
        self.popular = frozenset(popular.split())
        self.fine = self.popular | frozenset(near.split())
        self.is_name = re.compile(name, re.IGNORECASE).fullmatch
        self.is_exact = re.compile(version, re.IGNORECASE).search
        self._shorter = {short: name for name in self.popular for short in _without_one(name)}

    def resembles(self, name: str) -> str | None:
        """The popular name that ``name`` is one edit away from."""
        if name in self.fine or len(name) > 60:
            return None
        near = (self._shorter.get(short) for short in _without_one(name))
        return next((p for p in near if p and _is_one_edit(name, p)), None)


def _without_one(name: str) -> list[str]:
    return [name, *(name[:i] + name[i + 1 :] for i in range(len(name)))]


def _is_one_edit(a: str, b: str) -> bool:
    """One letter more, less or different, or two neighbours swapped."""
    a, b = sorted((a, b), key=len)
    i = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), len(a))
    if len(a) < len(b):
        return a[i:] == b[i + 1 :]
    return a[i + 1 :] == b[i + 1 :] or (
        a[i : i + 2] == b[i : i + 2][::-1] and a[i + 2 :] == b[i + 2 :]
    )


_PYPI = _Registry(
    *("PyPI", _POPULAR_PYTHON, _NEAR_PYTHON, r"[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?"),
    version=r"(?:^|,)\s*===?\s*[^\s,*]+\s*(?:,|$)",
)
_NPM = _Registry(
    *("npm", _POPULAR_NPM, _NEAR_NPM, r"(?:@[a-z0-9~-][a-z0-9._~-]*/)?[a-z0-9~-][a-z0-9._~-]*"),
    version=r"^[=v]?\d+\.\d+\.\d+(?:[-+][\w.+-]+)?$",
)


class _Entry(NamedTuple):
    line: int
    name: str
    version: str | None = None  # None: from a local folder, or it doesn't matter
    url: str = ""
    code: str = ""  # a finding that is ready
    severity: Severity = Severity.HIGH
    message: str = ""


# ---------------------------------------------------------------------------
# Reading the files
# ---------------------------------------------------------------------------

_URL = re.compile(r"(?:git\+|hg\+|svn\+|bzr\+)?[a-z][a-z0-9.+-]*://|git@", re.IGNORECASE)
_LOCAL = re.compile(r"file:|\.{0,2}[/\\]|\.{1,2}$|~|[a-z]:[/\\]", re.IGNORECASE)
_REQUIREMENT = re.compile(
    r"([^\s\[\](){}<>=!~;@,'\"/:\\$]+)\s?(?:\[[^\[\]]*\])?\s?"
    r"(?:@\s?(?P<url>\S+)|\((?P<inner>[^()]*)\)"
    r"|(?P<version>(?:(?:===?|[<>!~]=|[<>])\s?[^\s,;=<>!~@()]+\s?,?\s?)*))\s?(?:;.*)?"
)
_OPTION = re.compile(r"(-[a-zA-Z]|--[a-z-]+)[\s=]*(.*)", re.DOTALL)
_OTHER_INDEX = ("-i", "--index-url", "--extra-index-url", "-f", "--find-links")


def _requirement(text: str, line: int) -> _Entry:
    """An entry as in requirements files and ``[project]`` (PEP 508)."""
    text, _, options = " ".join(text.split()).partition(" --")
    hashed = "#sha256=" if "hash=" in options else ""
    if _URL.match(text):
        egg = re.search(r"[#&]egg=([\w.-]+)", text)
        return _Entry(line, egg.group(1) if egg else "", url=text + hashed)
    if _LOCAL.match(text):
        return _Entry(line, "")
    match = _REQUIREMENT.fullmatch(text)
    if not match:
        return _Entry(line, "", code="not-checked", message="Not checked: can't read this entry")
    if match["url"]:
        is_local = _LOCAL.match(match["url"])
        return _Entry(line, match.group(1), url="" if is_local else match["url"] + hashed)
    return _Entry(line, match.group(1), match["inner"] or match["version"] or "")


def _read_requirements(text: str) -> Iterator[_Entry]:
    entry, first = "", 0
    for number, line in enumerate(text.split("\n"), 1):
        first = first or number
        if line.endswith("\\") and not line.lstrip().startswith("#"):
            entry += line[:-1]
            continue
        entry = re.sub(r"(?:^|\s)#.*", "", entry + line).strip()
        option = _OPTION.fullmatch(entry)
        if not option:
            if entry:
                yield _requirement(entry, first)
        elif option.group(1) in ("-e", "--editable"):
            yield _requirement(option.group(2), first)
        elif option.group(1) in ("-r", "--requirement", "-c", "--constraint"):
            yield _Entry(first, option.group(2), code="include")
        elif option.group(1) in _OTHER_INDEX:
            yield _other_index(first)
        entry, first = "", 0


def _other_index(line: int) -> _Entry:
    message = (
        "Packages also come from another index: a name can be taken there, or on the first one"
    )
    return _Entry(line, "", code="other-index", severity=Severity.MEDIUM, message=message)


def _toml() -> Any:
    for name in ("tomllib", "tomli"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    return None


def _table(value: Any, *keys: str) -> dict[str, Any]:
    for key in keys:
        value = value.get(key, {})
        if not isinstance(value, dict):
            raise ValueError(f"{key} is not a table")
    return dict(value)


def _read_pyproject(text: str) -> Iterator[_Entry]:
    if (toml := _toml()) is None:
        raise ValueError("reading TOML needs Python 3.11, or the package tomli")
    data = toml.loads(text)
    lines: dict[str, int] = {}
    for number, line in enumerate(text.split("\n"), 1):
        for match in re.finditer(r'"([^"]*)"|\'([^\']*)\'|^\s*([\w.-]+)\s*=', line):
            lines.setdefault(next(filter(None, match.groups()), ""), number)

    project, tool = _table(data, "project"), _table(data, "tool")
    if "dependencies" in project.get("dynamic", []):
        message = "Not checked: the dependencies are not in this file, the build adds them"
        yield _Entry(
            lines.get("dynamic", 0), "", code="not-checked", severity=Severity.LOW, message=message
        )
    uv, poetry = _table(tool, "uv"), _table(tool, "poetry")
    groups = [
        project.get("dependencies", []),
        *_table(project, "optional-dependencies").values(),
        _table(data, "build-system").get("requires", []),
        *_table(data, "dependency-groups").values(),
        *(uv.get(f"{kind}-dependencies", []) for kind in ("dev", "constraint", "override")),
        *_table(tool, "pdm", "dev-dependencies").values(),
    ]
    for name in _table(tool, "hatch", "envs"):
        environment = _table(tool, "hatch", "envs", name)
        groups += (environment.get(f"{kind}dependencies", []) for kind in ("", "extra-"))
    for group in groups:
        for item in group if isinstance(group, list) else [group]:
            if isinstance(item, dict) and "include-group" in item:
                continue
            if not isinstance(item, str):
                raise ValueError("a list of dependencies has something else in it than text")
            yield _requirement(item, lines.get(item, 0))

    tables = [
        _table(poetry, "dependencies"),
        _table(poetry, "dev-dependencies"),
        _table(uv, "sources"),
    ]
    tables += (_table(poetry, "group", name, "dependencies") for name in _table(poetry, "group"))
    for table in tables:
        for name, value in table.items():
            for item in value if isinstance(value, list) else [value]:
                source = item if isinstance(item, dict) else {"version": item}
                url = str(source.get("git") or source.get("url") or "")
                url += f"@{source['rev']}" if "rev" in source else ""
                version = source.get("version")
                exact = isinstance(version, str) and re.match(r"\d[\w.]*$", version)
                if name != "python":
                    yield _Entry(
                        lines.get(name, 0), name, f"=={version}" if exact else version, url
                    )
    for _ in uv.get("index", []) or poetry.get("source", []):
        yield _other_index(lines.get("index-url", 0))


def _read_package_json(text: str) -> Iterator[_Entry]:
    data, lines = load_json(text)
    if not isinstance(data, dict):
        raise ValueError("it is not an object")
    fields = ["dependencies", "devDependencies", "optionalDependencies", "peerDependencies"]
    pending: list[tuple[tuple[str, ...], Any]] = [
        ((field,), data[field]) for field in [*fields, "overrides", "resolutions"] if field in data
    ]
    while pending:
        path, table = pending.pop()
        if not isinstance(table, dict):
            raise ValueError(f"{path[0]} is not an object")
        for key, value in table.items():
            line = lines.find(*path[-2:], key)
            if key == ".":  # the package that the object is about
                continue
            if path[0] not in fields:  # "**/name", "name@4": which one to replace
                key = re.sub(r"(?<=.)@.*", "", re.sub(r"^.*/(?=@)|^[^@]*/", "", key))
                if isinstance(value, dict):
                    pending.append(((*path, key), value))
                    continue
            if not isinstance(value, str):
                raise ValueError(f"a version in {path[0]} is not text")
            if alias := re.fullmatch(r"npm:(@?[^@]+)(?:@(.*))?", value):
                key, value = alias.group(1), alias.group(2) or ""
            if re.match(r"(?:file|link|portal|workspace|catalog|patch):|[.~]{0,2}/|\$", value):
                continue
            is_url = _URL.match(value) or re.match(r"\w+:|[\w.-]+/[\w.-]+(?:#|$)", value)
            version = None if path[0] == "peerDependencies" else value
            yield _Entry(line, key, url=value) if is_url else _Entry(line, key, version)


_READERS: dict[str, tuple[_Registry, Callable[[str], Iterator[_Entry]]]] = {
    "package.json": (_NPM, _read_package_json),
    "pyproject.toml": (_PYPI, _read_pyproject),
}


# ---------------------------------------------------------------------------
# Judging the entries
# ---------------------------------------------------------------------------


def _judge(
    entry: _Entry, registry: _Registry, known: Collection[str]
) -> Iterator[tuple[str, Severity, str]]:
    if entry.code:
        yield entry.code, entry.severity, entry.message
        return
    name = _normalized(entry.name) if registry is _PYPI else entry.name
    if name and name not in known:
        if not entry.name.isascii():
            copied = normalize(entry.name).text.lower()
            message = f"The name {entry.name!r} has characters that only look like plain letters"
            message += f", and imitates {copied!r}" if copied in registry.popular else ""
            yield "look-alike-name", Severity.HIGH, message
        elif not registry.is_name(entry.name):
            yield "not-checked", Severity.HIGH, f"Not checked: {registry.title} has no such names"
        elif popular := registry.resembles(name):
            message = f"{entry.name!r} is one letter away from the popular {popular!r}"
            yield "misspelled-package", Severity.HIGH, message
    if entry.url:
        severity, message = Severity.MEDIUM, "and what is there can change: no commit or hash"
        if re.search(r"[@#][0-9a-f]{40,64}\b|#sha256=", entry.url):
            severity, message = Severity.LOW, "but is fixed by a commit or hash"
        if re.match(r"(?:\w+\+)?(?:http|git)://", entry.url, re.IGNORECASE):
            severity, message = Severity.HIGH, "over a connection that anyone on the way can change"
        yield "direct-url", severity, f"Comes from an address, not from {registry.title}, {message}"
    elif entry.version is not None and not registry.is_exact(entry.version):
        yield "unpinned-package", Severity.LOW, f"{entry.name!r} has no exact version"


# ---------------------------------------------------------------------------
# Asking the registry
# ---------------------------------------------------------------------------


def _fetch(url: str) -> tuple[int, bytes]:
    headers = {
        "User-Agent": "python-urllib",
        "Accept": "application/vnd.pypi.simple.v1+json, application/json;q=0.9",
    }
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=20
        ) as answer:
            data = answer.read(_MAX_ANSWER + 1)
            if len(data) > _MAX_ANSWER:
                raise ValueError("the answer is too large")
            return answer.status, data
    except urllib.error.HTTPError as e:
        return e.code, b""


def _look_up(name: str, registry: _Registry, days: int, fetch: Fetch) -> tuple[str, str] | None:
    """What is wrong with this package. Raises if that isn't known."""
    quoted = urllib.parse.quote(name, safe="@")
    npm = registry is _NPM
    url = f"https://registry.npmjs.org/{quoted}" if npm else f"https://pypi.org/simple/{quoted}/"
    status, body = fetch(url)
    if status == 404:
        message = "has no such package. A model may have invented the name, and anyone can take it"
        return "unknown-package", message
    if status != 200:
        raise ValueError(f"status {status}")
    data = json.loads(body)
    if npm:
        dates = [data["time"]["created"]]
        withdrawn = "unpublished" in data["time"] or str(
            data.get("dist-tags", {}).get("latest")
        ).endswith("-security")
    else:
        dates = [file["upload-time"] for file in data["files"]]
        withdrawn = not dates or data.get("project-status", {}).get("status") == "quarantined"
    if withdrawn:
        return "withdrawn-package", "has withdrawn this package, or has nothing to install for it"
    first = min(datetime.date.fromisoformat(date[:10]) for date in dates)
    age = (datetime.datetime.now(datetime.timezone.utc).date() - first).days
    if age < days:
        return "new-package", f"has had this package only since {first}"
    return None


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------

_MANIFEST = re.compile(
    r"(?:^|/)(?:requirements[^/]*\.(?:txt|in)|requirements/[^/]+\.(?:txt|in)|pyproject\.toml"
    r"|package\.json)$",
    re.IGNORECASE,
)


def check_packages(
    paths: str | Path | Iterable[str | Path],
    *,
    online: bool = False,
    known: Iterable[str] = (),
    min_age_days: int = 30,
    fetch: Fetch = _fetch,
) -> list[PackageFinding]:
    """Check the dependencies in these files, or in the files below these folders.

    ``known`` are names you vouch for, such as packages of your own: they are
    neither compared with popular ones nor looked up.

    ``online=True`` asks PyPI and npm for every other name that isn't on the
    built-in list. A package that is younger than ``min_age_days`` is a finding.
    ``fetch`` gets a URL and returns the status and the body; replace it to go
    through a mirror. The most severe findings come first.
    """
    return _check(paths, online, known, min_age_days, fetch)[0]


def _check(
    paths: str | Path | Iterable[str | Path],
    online: bool,
    known: Iterable[str],
    min_age_days: int,
    fetch: Fetch,
) -> tuple[list[PackageFinding], int]:
    if isinstance(known, str):
        raise TypeError("expected several names, not one text")
    accepted = {form for name in known for form in (name, _normalized(name))}
    findings: list[PackageFinding] = []

    def add(file: str, line: int, name: str, code: str, severity: Severity, message: str) -> None:
        risks = ("ASI04", "MCP04")
        findings.append(PackageFinding(file, line, code, severity, message, risks, name[:100]))

    pending: list[tuple[str, str, str]] = []  # path, name to show, folder that it may refer to
    several = not isinstance(paths, (str, Path))
    for given in paths if not isinstance(paths, (str, Path)) else [paths]:
        path = os.path.realpath(given)
        if not os.path.isdir(path):
            os.stat(path)  # raises FileNotFoundError
            if not re.search(r"\.(?:txt|in)$|(?:^|[/\\])(?:pyproject\.toml|package\.json)$", path):
                raise ValueError(f"don't know how to read {os.path.basename(path)}")
            pending.append((path, str(given), os.path.dirname(path)))
            continue
        files = [file for file in walk(path) if file.folder or _MANIFEST.search(file.name)]
        if not files:
            raise ValueError(f"no requirements*.txt, pyproject.toml or package.json in {given}")
        for file in files:
            shown = f"{given}/{file.name}" if several else file.name
            if file.problem:
                certain = file.inside or not file.folder
                severity = Severity.HIGH if certain else Severity.LOW
                add(shown, 0, "", "not-checked", severity, f"Not checked: {file.problem}")
            else:
                pending.append((file.path, shown, path))

    names: dict[tuple[_Registry, str], tuple[str, int, str]] = {}
    seen: set[str] = set()
    while pending:
        path, shown, root = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        registry, read = _READERS.get(os.path.basename(path).lower(), (_PYPI, _read_requirements))
        try:
            entries = list(read(read_text(path)))
        except (ValueError, RecursionError) as e:
            add(shown, 0, "", "not-checked", Severity.HIGH, f"Not checked: {e}")
            continue
        for entry in entries:
            if entry.code == "include":
                target = os.path.realpath(os.path.join(os.path.dirname(path), entry.name))
                if _URL.match(entry.name):
                    entry = _Entry(entry.line, "", url=entry.name)
                elif os.path.isfile(target) and is_below(root, target):
                    also = os.path.normpath(os.path.join(os.path.dirname(shown), entry.name))
                    pending.append((target, also, root))
                    continue
                else:
                    message = "Not checked: refers to a file that is missing or outside the folder"
                    entry = _Entry(entry.line, "", code="not-checked", message=message)
            for problem in _judge(entry, registry, accepted):
                add(shown, entry.line, entry.name, *problem)
            name = _normalized(entry.name) if registry is _PYPI else entry.name
            vouched = entry.url or name in accepted or name in registry.popular
            if not vouched and registry.is_name(name):
                names.setdefault((registry, name), (shown, entry.line, entry.name))

    failures = 0
    for (registry, name), (shown, line, written) in names.items() if online else ():
        try:
            if failures == 3:
                raise ValueError("not asked, after three failures in a row")
            wrong = _look_up(name, registry, min_age_days, fetch)
        except Exception as e:  # whatever went wrong: not to know is not a pass
            failures = min(failures + 1, 3)
            message = f"Couldn't look up {written!r} in {registry.title}: {type(e).__name__}: {e}"
            add(shown, line, written, "lookup-failed", Severity.HIGH, message[:300])
            continue
        failures = 0
        if wrong:
            message = f"{written!r}: {registry.title} {wrong[1]}"
            add(shown, line, written, wrong[0], Severity.HIGH, message)
    once = dict.fromkeys(findings)  # the same requirement can be in two extras
    return sorted(once, key=lambda f: (-f.severity, f.file, f.line, f.code)), len(seen)


def audit_packages(
    paths: str | Path | Iterable[str | Path],
    *,
    online: bool = False,
    known: Iterable[str] = (),
    min_age_days: int = 30,
    fetch: Fetch = _fetch,
    reviewed: Collection[str] = (),
    as_json: bool = False,
) -> tuple[str, int]:
    """:func:`check_packages` for the command line: the report and the exit code."""
    findings, files = _check(paths, online, known, min_age_days, fetch)
    return report(findings, files, reviewed, as_json)


__all__ = ["PackageFinding", "audit_packages", "check_packages"]
