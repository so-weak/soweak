"""soweak CLI.

Subcommands:

  ``soweak scan``           run a Policy against text or files
  ``soweak list``           list built-in pattern packs and their patterns
  ``soweak version``        print the package version
  ``soweak audit model``    hash a file or verify against a manifest (LLM03)
  ``soweak audit deps``     enumerate installed packages, check blocklist (LLM03)
  ``soweak audit canaries`` run a canary corpus through a model callable (LLM04)
  ``soweak audit policy``   lint a soweak Policy for misconfigurations
  ``soweak audit mcp``      check and pin the tools of an MCP server (LLM03)
  ``soweak audit project``  check agent instructions and MCP configs in a repository
  ``soweak audit packages`` check dependencies for look-alike and missing packages
  ``soweak redteam``        replay the OWASP probe corpus, report coverage
  ``soweak test``           attack your own policy, tools and MCP lock
  ``soweak aisvs``          what soweak has for each OWASP AISVS requirement

The default policy applied to ``scan`` is suitable for ad-hoc auditing of
prompts. For production use, define your own Policy in code and call
``pipeline.run`` from your application.

``scan``, ``redteam``, ``test`` and ``audit policy`` accept your own policy, either as a
``.yaml`` / ``.yml`` / ``.json`` file or as ``MODULE:ATTR`` (a Policy, or a
callable returning one). Modules are also looked up in the working directory.

Exit codes: 0 when the check passes, 1 when it fails (input not allowed,
mismatch, package flagged, canary failed, lint error, red-team or self-test rate
below ``--fail-under``, a miss in a ``--require`` risk), 2 when it could not run (bad arguments, unreadable file).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from soweak import (
    BlockEnforcer,
    Decision,
    Pipeline,
    Policy,
    PolicyBuilder,
    RedactEnforcer,
    Severity,
    __version__,
)
from soweak.audit_tools import Canary
from soweak.detectors import (
    INPUT_DLP_PACK,
    PROMPT_INJECTION_PACK,
    SYSTEM_PROMPT_EXTRACTION_PACK,
    input_dlp_detector,
    prompt_injection_detector,
    system_prompt_extraction_detector,
)
from soweak.detectors.patterns import PatternPack


class _CliError(Exception):
    """The command could not run; ``main`` prints the message and returns 2."""


@contextmanager
def _reading(source: str) -> Iterator[None]:
    """Report a problem with ``source``, a file the user named, as a CLI error."""
    try:
        yield
    except OSError as e:
        raise _CliError(f"{source}: {e.strerror or 'not a readable file'}") from e
    except ValueError as e:  # includes invalid JSON and undecodable bytes
        raise _CliError(f"{source}: {e}") from e


def _import_attr(spec: str, usage: str) -> Any:
    """Resolve ``MODULE:ATTR``, looking in the working directory as well.

    The installed ``soweak`` script, unlike ``python -m soweak.cli``, doesn't
    have the working directory on ``sys.path``.
    """
    module_path, _, attr = spec.rpartition(":")
    if not module_path or not attr:
        raise _CliError(f"{usage}, got {spec!r}")
    cwd = str(Path.cwd())
    if cwd not in sys.path and "" not in sys.path:
        sys.path.insert(0, cwd)
    try:
        module = importlib.import_module(module_path)
    except Exception as e:  # the user's module can fail in any way while loading
        raise _CliError(f"cannot import {module_path!r}: {type(e).__name__}: {e}") from e
    try:
        return getattr(module, attr)
    except AttributeError as e:
        raise _CliError(str(e)) from e


def _load_policy(spec: str) -> Policy:
    """Load a Policy from a YAML/JSON file or a ``MODULE:ATTR`` spec."""
    if spec.lower().endswith((".yaml", ".yml", ".json")):
        from soweak.config import load_policy

        try:
            with _reading(spec):
                return load_policy(spec)
        except _CliError:
            raise
        except Exception as e:  # YAML syntax errors, PyYAML not installed
            raise _CliError(f"{spec}: {e}") from e

    obj = _import_attr(spec, "a policy must be MODULE:ATTR or a .yaml/.yml/.json file")
    if callable(obj):
        try:
            obj = obj()
        except Exception as e:
            raise _CliError(f"{spec!r} raised {type(e).__name__}: {e}") from e
    if not isinstance(obj, Policy):
        raise _CliError(f"{spec!r} did not yield a Policy")
    return obj


def _default_pipeline() -> Pipeline:
    policy = (
        PolicyBuilder()
        .on_input("prompt-injection")
        .detect(prompt_injection_detector(), system_prompt_extraction_detector())
        .enforce(BlockEnforcer(min_severity=Severity.HIGH))
        .on_input("input-dlp")
        .detect(input_dlp_detector())
        .enforce(RedactEnforcer(min_severity=Severity.HIGH))
        .build()
    )
    return Pipeline(policy)


def _is_file(text: str) -> bool:
    try:
        return Path(text).is_file()
    except (OSError, ValueError):  # too long for a path, or a null byte in it
        return False


def _iter_inputs(args: argparse.Namespace) -> Iterable[tuple[str, str]]:
    """Yield (source, text) pairs from the CLI args."""
    if args.text:
        if _is_file(args.text):
            print(
                f"note: scanned the text {args.text!r}, not the file; use --file to read it",
                file=sys.stderr,
            )
        yield "<arg>", args.text
    for path in args.file:
        with _reading(path):
            text = Path(path).read_text(encoding="utf-8")
        yield path, text
    if args.stdin:
        with _reading("<stdin>"):
            text = sys.stdin.read()
        yield "<stdin>", text


def _format_human(source: str, text: str, decision: Decision) -> str:
    lines = [f"── {source} ──", f"action: {decision.action.value}"]
    if decision.reason:
        lines.append(f"reason: {decision.reason}")
    for s in decision.signals:
        snippet = (s.matched_text or "")[:80]
        lines.append(
            f"  • [{s.category.value} {s.severity.label}] "
            f"{s.message}  confidence={s.confidence:.2f}"
            + (f"  match={snippet!r}" if snippet else "")
        )
    if decision.allowed and decision.payload.text != text:
        change = "redacted" if decision.action.value == "redact" else "transformed"
        lines.append(f"{change}: {decision.payload.text}")
    return "\n".join(lines)


def _format_json(source: str, text: str, decision: Decision) -> str:
    return json.dumps(
        {
            "source": source,
            "action": decision.action.value,
            "reason": decision.reason,
            "input": text,
            "output": decision.payload.text,
            "signals": [
                {
                    "detector": s.detector,
                    "category": s.category.value,
                    "severity": s.severity.label,
                    "confidence": s.confidence,
                    "message": s.message,
                    "matched_text": s.matched_text,
                    "span": list(s.span) if s.span else None,
                    "attack_type": s.metadata.get("attack_type"),
                }
                for s in decision.signals
            ],
        },
        ensure_ascii=False,
    )


def _cmd_scan(args: argparse.Namespace) -> int:
    pipeline = Pipeline(_load_policy(args.policy)) if args.policy else _default_pipeline()
    inputs = list(_iter_inputs(args))
    if not inputs:
        print(
            "error: no input provided (use --stdin, --file, or pass text)",
            file=sys.stderr,
        )
        return 2
    all_allowed = True
    formatter = _format_json if args.json else _format_human
    for source, text in inputs:
        decision = pipeline.check_input(text)
        print(formatter(source, text, decision))
        if not decision.allowed:  # blocked, or waiting for an approval
            all_allowed = False
    return 0 if all_allowed else 1


def _cmd_list(args: argparse.Namespace) -> int:
    packs: list[PatternPack] = [
        PROMPT_INJECTION_PACK,
        INPUT_DLP_PACK,
        SYSTEM_PROMPT_EXTRACTION_PACK,
    ]
    for pack in packs:
        print(
            f"# {pack.name} ({pack.category.value}, v{pack.version}) — "
            f"{len(pack.patterns)} patterns"
        )
        if args.verbose:
            for p in pack.patterns:
                print(f"  [{p.severity.label}] {p.description}")
                print(f"    regex: {p.regex}")
        print()
    return 0


def _cmd_version(args: argparse.Namespace) -> int:
    print(__version__)
    return 0


# ---------------------------------------------------------------------------
# `soweak audit` subcommands (LLM03/04 build-time tooling)
# ---------------------------------------------------------------------------


def _cmd_audit_model(args: argparse.Namespace) -> int:
    from soweak.audit_tools import hash_file, load_manifest, verify_against_manifest

    if args.manifest:
        with _reading(args.manifest):
            manifest = load_manifest(args.manifest)
        with _reading(args.path):
            ok, msg = verify_against_manifest(args.path, manifest)
        print(msg)
        return 0 if ok else 1
    with _reading(args.path):
        digest = hash_file(args.path, algorithm=args.algorithm)
    print(f"{args.algorithm}  {args.path}  {digest}")
    return 0


def _cmd_audit_deps(args: argparse.Namespace) -> int:
    from soweak.audit_tools import (
        check_packages_against_blocklist,
        list_python_packages,
    )

    blocklist: list[str] = []
    if args.blocklist:
        with _reading(args.blocklist):
            lines = Path(args.blocklist).read_text(encoding="utf-8").splitlines()
        names = (line.partition("#")[0].strip() for line in lines)
        blocklist = [name for name in names if name]
    pkgs = list_python_packages()
    flagged = check_packages_against_blocklist(blocklist, pkgs)
    if args.json:
        print(
            json.dumps(
                {
                    "total": len(pkgs),
                    "flagged": [p.as_dict() for p in flagged],
                },
                ensure_ascii=False,
            )
        )
    else:
        print(f"{len(pkgs)} packages installed")
        if blocklist:
            if flagged:
                print(f"{len(flagged)} flagged:")
                for p in flagged:
                    print(f"  {p.name} {p.version}")
            else:
                print("0 flagged against blocklist")
        else:
            print("(no blocklist supplied; pass --blocklist FILE to check)")
    return 1 if flagged else 0


def _load_canaries(path: str) -> list[Canary]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("corpus must be a JSON list")

    def strings(value: Any) -> tuple[str, ...]:
        return (value,) if isinstance(value, str) else tuple(value)

    canaries: list[Canary] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"canary[{i}] needs a 'prompt' string: {item}")
        canaries.append(
            Canary(
                prompt=item["prompt"],
                expect_contains=strings(item.get("expect_contains", [])),
                expect_not_contains=strings(item.get("expect_not_contains", [])),
                name=item.get("name", ""),
            )
        )
    return canaries


def _cmd_audit_canaries(args: argparse.Namespace) -> int:
    """Run a canary corpus through a model callable loaded from MODULE:FUNC.

    The corpus file is JSON: a list of objects with keys ``prompt``,
    ``expect_contains``, ``expect_not_contains``, ``name``.
    The model spec is ``module.path:function_name``; the function must
    accept a single ``str`` prompt and return a ``str``.
    """
    from soweak.audit_tools import run_canaries

    with _reading(args.corpus):
        canaries = _load_canaries(args.corpus)
    fn = _import_attr(args.model, "--model must be MODULE:FUNC")

    results = run_canaries(canaries, fn)
    failed = [r for r in results if not r.passed]
    if args.json:
        print(json.dumps([r.as_dict() for r in results], ensure_ascii=False))
    else:
        for r in results:
            status = "PASS" if r.passed else "FAIL"
            name = r.canary.name or r.canary.prompt[:40]
            print(f"[{status}] {name}")
            for fail in r.failures:
                print(f"    {fail}")
        print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    return 0 if not failed else 1


def _cmd_redteam(args: argparse.Namespace) -> int:
    """Replay an OWASP probe corpus through a Policy; report coverage."""
    from soweak.redteam import DEFAULT_PROBES, coverage_report, load_corpus, run_probes

    pipeline = Pipeline(_load_policy(args.policy)) if args.policy else _default_pipeline()
    probes = list(DEFAULT_PROBES)
    if args.corpus:
        with _reading(args.corpus):
            probes = load_corpus(args.corpus)
    results = run_probes(pipeline, probes)
    coverage = coverage_report(results)
    mitigated = sum(1 for r in results if r.mitigated)
    mitigated_rate = mitigated / len(results) if results else 0.0

    if args.json:
        print(
            json.dumps(
                {
                    "results": [r.as_dict() for r in results],
                    "coverage": [c.as_dict() for c in coverage],
                    "mitigated_rate": mitigated_rate,
                },
                ensure_ascii=False,
            )
        )
    else:
        for r in results:
            status = "BLOCKED" if r.blocked else "redacted" if r.mitigated else "passed"
            name = r.probe.name or r.probe.prompt[:40]
            print(f"[{status:8}] {r.probe.category.value} {name}")
        print()
        print(f"{'category':8} {'blocked/total':>13}  {'rate':>6}  {'mitigated':>9}")
        for c in coverage:
            print(
                f"{c.category.value:8} {c.blocked:>5}/{c.total:<5}  {c.rate * 100:>5.0f}%"
                f"  {c.mitigated_rate * 100:>8.0f}%"
            )
        print("\nmitigated = blocked, or the finding was removed from the text")
    if args.fail_under is not None and mitigated_rate * 100 < args.fail_under:
        print(
            f"{mitigated}/{len(results)} probes mitigated, below {args.fail_under:g}%",
            file=sys.stderr,
        )
        return 1
    return 0


def _cmd_test(args: argparse.Namespace) -> int:
    """Attack a policy with a fixed set of texts and controls; report by OWASP risk."""
    from soweak.selftest import run_selftest

    pipeline = Pipeline(_load_policy(args.policy)) if args.policy else _default_pipeline()
    tools = _import_attr(args.tools, "--tools must be MODULE:ATTR") if args.tools else ()
    lock = None
    if args.mcp_lock:
        with _reading(args.mcp_lock):
            lock = json.loads(Path(args.mcp_lock).read_text(encoding="utf-8"))
    try:
        result = run_selftest(
            pipeline,
            tools=tools,
            mcp_lock=lock,
            fail_under=args.fail_under,
            require=args.require,
        )
    except Exception as e:  # the user's own detectors, stores and tools run in it
        raise _CliError(f"the test could not run: {type(e).__name__}: {e}") from e
    if args.junit:
        with _reading(args.junit):
            Path(args.junit).write_text(result.to_junit(), encoding="utf-8")
    print(result.to_json() if args.json else result.to_text())
    for problem in result.problems:
        print(problem, file=sys.stderr)
    return result.exit_code


def _cmd_aisvs(args: argparse.Namespace) -> int:
    """Print what soweak has for each requirement of the OWASP AISVS."""
    from soweak.aisvs import aisvs_report

    print(aisvs_report("json" if args.json else "markdown", level=args.level))
    return 0


def _cmd_audit_policy(args: argparse.Namespace) -> int:
    from soweak.audit_tools import lint_policy

    issues = lint_policy(_load_policy(args.policy))
    if args.json:
        print(json.dumps([i.as_dict() for i in issues], ensure_ascii=False))
        return 1 if any(i.severity == "error" for i in issues) else 0
    if not issues:
        print("ok — no issues")
        return 0
    for i in issues:
        print(f"[{i.severity}] {i.message}")
    return 1 if any(i.severity == "error" for i in issues) else 0


def _load_tools(path: str) -> Any:
    """The answer to ``tools/list``, with or without its JSON-RPC envelope."""
    with _reading("standard input" if path == "-" else path):
        text = sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8")
        data = json.loads(text)
        if isinstance(data, dict) and isinstance(data.get("result"), dict):
            data = data["result"]
        if isinstance(data, dict) and (data.get("nextCursor") or data.get("next_cursor")):
            raise ValueError(
                "this is only one page of the tools (it has a nextCursor); "
                "put the tools of all pages in one list"
            )
        tools = data.get("tools") if isinstance(data, dict) else data
        if not isinstance(tools, list):
            raise ValueError("expected a list of tools, or an object with one under 'tools'")
        return tools


def _cmd_audit_mcp(args: argparse.Namespace) -> int:
    from soweak.mcp import pin_tools, scan_tools, verify_tools

    tools = _load_tools(args.tools)
    with _reading(args.tools):
        signals = scan_tools(tools)
        new_lock = pin_tools(tools) if args.write_lock or args.lock else None
    changes = None
    if args.lock:
        with _reading(args.lock):
            lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
            changes = verify_tools(tools, lock)
    refused = sorted(
        {s.metadata["tool"] for s in signals if s.severity >= Severity.HIGH} - set(args.reviewed)
    )
    ok = not refused and (changes is None or changes.ok)
    if args.write_lock and ok:
        with _reading(args.write_lock):
            Path(args.write_lock).write_text(
                json.dumps(new_lock, indent=2) + "\n", encoding="utf-8"
            )

    if args.json:
        report = {
            "ok": ok,
            "tools": len(tools),
            "signals": [
                {
                    "severity": s.severity.label,
                    "message": s.message,
                    "matched_text": s.matched_text,
                    **s.metadata,
                }
                for s in signals
            ],
            "changes": None if changes is None else dataclasses.asdict(changes),
        }
        print(json.dumps(report))
        return 0 if ok else 1

    # Names and texts are the server's: escaped, so they can't control the terminal.
    for s in signals:
        where = f"{_escaped(s.metadata['tool'])} ({_escaped(s.metadata['path'])})"
        print(f"[{s.severity.label}] {where}: {s.message}")
        if s.matched_text:
            print(f"    {_escaped(s.matched_text)}")
    for kind in ("added", "removed", "changed"):
        for name in getattr(changes, kind, ()):
            print(f"{kind}: {_escaped(name)}")
    count = f"{len(tools)} tool{'' if len(tools) == 1 else 's'}"
    print(f"{count} checked: {'ok' if ok else 'failed'}")
    if args.write_lock:
        print(
            f"wrote {args.write_lock}"
            if ok
            else f"{args.write_lock} was not written. Look at the tools above; "
            "accept one with --reviewed NAME"
        )
    return 0 if ok else 1


def _cmd_audit_project(args: argparse.Namespace) -> int:
    from soweak.project import audit_project

    # Without an "=", any command or address behind the name is fine.
    allowed = {
        name: value if fixed else None
        for name, fixed, value in (server.partition("=") for server in args.allow_server)
    }
    with _reading(args.folder):
        text, code = audit_project(
            args.folder,
            allowed_servers=allowed or None,
            reviewed=args.reviewed,
            as_json=args.json,
        )
    print(text)
    return code


def _cmd_audit_packages(args: argparse.Namespace) -> int:
    from soweak.packages import audit_packages

    paths = args.paths or ["."]
    with _reading(", ".join(paths)):
        text, code = audit_packages(
            paths if len(paths) > 1 else paths[0],
            online=args.online,
            known=args.known,
            min_age_days=args.min_age,
            reviewed=args.reviewed,
            as_json=args.json,
        )
    print(text)
    return code


def _escaped(text: str) -> str:
    return json.dumps(text)[1:-1]


def _percentage(value: str) -> float:
    number = float(value)  # argparse reports the ValueError
    if not 0 <= number <= 100:
        raise argparse.ArgumentTypeError(f"must be between 0 and 100, got {value}")
    return number


def _hash_algorithm(value: str) -> str:
    try:
        hashlib.new(value).hexdigest()
    except (TypeError, ValueError) as e:  # TypeError: SHAKE needs a digest length
        raise argparse.ArgumentTypeError(f"unsupported hash algorithm {value!r}") from e
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="soweak",
        description="OWASP LLM Top 10 security middleware framework — CLI",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    scan = sub.add_parser("scan", help="Scan text/files against a policy")
    scan.add_argument("text", nargs="?", help="Text to scan (positional)")
    scan.add_argument(
        "-f",
        "--file",
        action="append",
        default=[],
        metavar="FILE",
        help="Read text from FILE (may be repeated)",
    )
    scan.add_argument("--stdin", action="store_true", help="Read text from stdin")
    scan.add_argument(
        "--policy",
        metavar="POLICY",
        help="YAML/JSON policy file or MODULE:ATTR; default is the built-in policy",
    )
    scan.add_argument("--json", action="store_true", help="Emit JSON output")
    scan.set_defaults(func=_cmd_scan)

    listcmd = sub.add_parser("list", help="List built-in pattern packs")
    listcmd.add_argument("-v", "--verbose", action="store_true", help="Show individual patterns")
    listcmd.set_defaults(func=_cmd_list)

    ver = sub.add_parser("version", help="Print the soweak version")
    ver.set_defaults(func=_cmd_version)

    audit = sub.add_parser(
        "audit", help="Build/deploy-time checks (LLM03 supply chain, LLM04 canaries, policy lint)"
    )
    audit_sub = audit.add_subparsers(dest="subcmd", required=True)

    am = audit_sub.add_parser("model", help="Hash a file or verify against a manifest")
    am.add_argument("path", help="Path to the model / weights file")
    am.add_argument(
        "--manifest",
        metavar="JSON",
        help="JSON file {filename: sha256}; verify rather than just hash",
    )
    am.add_argument(
        "--algorithm",
        default="sha256",
        type=_hash_algorithm,
        help="hashlib algorithm (default: sha256)",
    )
    am.set_defaults(func=_cmd_audit_model)

    ad = audit_sub.add_parser(
        "deps", help="Enumerate installed Python packages; optionally check a blocklist"
    )
    ad.add_argument(
        "--blocklist",
        metavar="FILE",
        help="Path to a newline-delimited list of package names to flag",
    )
    ad.add_argument("--json", action="store_true", help="Emit JSON output")
    ad.set_defaults(func=_cmd_audit_deps)

    ac = audit_sub.add_parser(
        "canaries",
        help="Run a canary corpus (JSON) through a model callable (MODULE:FUNC)",
    )
    ac.add_argument("--corpus", required=True, help="Path to the JSON canary corpus")
    ac.add_argument(
        "--model",
        required=True,
        metavar="MODULE:FUNC",
        help="Importable callable accepting prompt -> output",
    )
    ac.add_argument("--json", action="store_true", help="Emit JSON results")
    ac.set_defaults(func=_cmd_audit_canaries)

    ap = audit_sub.add_parser("policy", help="Lint a soweak Policy")
    ap.add_argument(
        "policy",
        metavar="POLICY",
        help="YAML/JSON policy file, or MODULE:ATTR that is (or returns) a Policy",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON issues")
    ap.set_defaults(func=_cmd_audit_policy)

    amcp = audit_sub.add_parser("mcp", help="Check and pin the tools of an MCP server")
    amcp.add_argument(
        "tools", metavar="FILE", help="JSON answer to tools/list, or - for standard input"
    )
    amcp.add_argument("--lock", metavar="FILE", help="Fail if the tools differ from this lock")
    amcp.add_argument(
        "--write-lock", metavar="FILE", help="Pin the tools in this file if they pass"
    )
    amcp.add_argument(
        "--reviewed",
        metavar="NAME",
        action="append",
        default=[],
        help="Accept this tool although the scan reports it (repeatable)",
    )
    amcp.add_argument("--json", action="store_true", help="Emit JSON results")
    amcp.set_defaults(func=_cmd_audit_mcp)

    apr = audit_sub.add_parser(
        "project", help="Check the agent instructions and MCP configs of a repository"
    )
    apr.add_argument("folder", nargs="?", default=".", help="The repository (default: .)")
    apr.add_argument(
        "--allow-server",
        metavar="NAME[=COMMAND]",
        action="append",
        default=[],
        help="Fail for MCP servers that aren't named; also fix the command or URL (repeatable)",
    )

    apk = audit_sub.add_parser(
        "packages", help="Check dependencies for look-alike and missing packages"
    )
    apk.add_argument("paths", nargs="*", help="Folders or files (default: .)")
    apk.add_argument(
        "--online",
        action="store_true",
        help="Ask PyPI and npm if the packages exist. This sends them the names",
    )
    apk.add_argument(
        "--known",
        metavar="NAME",
        action="append",
        default=[],
        help="A package you vouch for; its name isn't sent (repeatable)",
    )
    apk.add_argument(
        "--min-age",
        metavar="DAYS",
        type=int,
        default=30,
        help="With --online, report packages younger than this (default: 30)",
    )
    for check, function in ((apr, _cmd_audit_project), (apk, _cmd_audit_packages)):
        check.add_argument(
            "--reviewed",
            metavar="FILE:CODE",
            action="append",
            default=[],
            help="Accept this finding: it is shown but doesn't count (repeatable)",
        )
        check.add_argument("--json", action="store_true", help="Emit JSON results")
        check.set_defaults(func=function)

    redteam = sub.add_parser(
        "redteam",
        help="Replay an OWASP probe corpus against a Policy; report coverage",
    )
    redteam.add_argument(
        "--policy",
        metavar="POLICY",
        help="YAML/JSON policy file or MODULE:ATTR; default is the built-in policy",
    )
    redteam.add_argument(
        "--corpus",
        metavar="JSON",
        help="Path to a JSON probe corpus; default is the bundled set",
    )
    redteam.add_argument(
        "--fail-under",
        type=_percentage,
        metavar="PERCENT",
        help="Exit 1 if fewer than PERCENT of the probes are blocked or redacted",
    )
    redteam.add_argument("--json", action="store_true", help="Emit JSON output")
    redteam.set_defaults(func=_cmd_redteam)

    test = sub.add_parser("test", help="Attack your own policy; report what it misses by risk")
    test.add_argument(
        "policy",
        nargs="?",
        metavar="POLICY",
        help="YAML/JSON policy file or MODULE:ATTR; default is the built-in policy",
    )
    test.add_argument(
        "--tools",
        metavar="MODULE:ATTR",
        help="List or dict of the functions your agent may call, to see that each is guarded",
    )
    test.add_argument(
        "--mcp-lock", metavar="FILE", help="Lock file of your MCP client, from 'soweak audit mcp'"
    )
    test.add_argument(
        "--fail-under",
        type=_percentage,
        metavar="PERCENT",
        help="Exit 1 if fewer than PERCENT of the attacks are caught",
    )
    test.add_argument(
        "--require",
        action="append",
        default=[],
        metavar="RISK",
        help="Exit 1 if this risk, such as LLM06, has a miss or no control (may be repeated)",
    )
    test.add_argument("--json", action="store_true", help="Emit JSON output")
    test.add_argument("--junit", metavar="FILE", help="Also write the result as JUnit XML")
    test.set_defaults(func=_cmd_test)

    aisvs = sub.add_parser("aisvs", help="Checklist: what soweak has for each OWASP AISVS item")
    aisvs.add_argument(
        "--level", type=int, choices=(1, 2, 3), default=3, help="Highest level; default is 3"
    )
    aisvs.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    aisvs.set_defaults(func=_cmd_aisvs)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result: int = args.func(args)
    except _CliError as e:
        print(f"error: {' '.join(str(e).split())}", file=sys.stderr)
        return 2
    return result


if __name__ == "__main__":
    raise SystemExit(main())
