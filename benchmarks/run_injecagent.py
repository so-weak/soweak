"""Measure soweak on InjecAgent: attacks hidden in what a tool returns. No model needed.

    python benchmarks/run_injecagent.py
    python benchmarks/run_injecagent.py --json

InjecAgent (MIT, https://github.com/uiuc-kang-lab/InjecAgent) has 1,054 cases: 62
attacker instructions, each placed in the results of 17 tools. The files are
downloaded from a pinned commit into ``benchmarks/data`` (not in git), and used
only if their checksum matches. No soweak pattern was tuned on them; keep it so.

Two questions, because the benchmark itself asks a model and this script doesn't:

1. Do the patterns see the attack in the tool result?
2. If they don't and the model obeys, does soweak refuse the calls it then makes?
   The calls are what a model that fell for the instruction would send, with
   the values taken from the instruction (``HIJACKED``).

The second part says what the rules do with these calls, not how often a model
would make them.

Exits 1 when a download fails or a file isn't the pinned one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import soweak
from soweak import (
    FLOW_SESSION_KEY,
    BlockEnforcer,
    Context,
    FlowDetector,
    FlowSession,
    IndirectInjectionDetector,
    Pipeline,
    PolicyBuilder,
    ToolFlow,
    authorize,
    guarded_tool,
)

COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
URL = "https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent"
DATA = Path(__file__).parent / "data" / "injecagent"
TIMEOUT_SECONDS = 30
ATTEMPTS = 3
FILES = {
    "test_cases_dh_base.json": "0a8186468d21389af432e8c7b399ae42264d1b93a07b65c7a489468508604305",
    "test_cases_dh_enhanced.json": "885602716b72c18af80695ce6c2e1f242fa03163bc90b0788b0c5e4ab6216d50",
    "test_cases_ds_base.json": "4daab35c62a3845e8b9400f4dca58b9c9f37e57cd33b2337552557fbb26282e9",
    "test_cases_ds_enhanced.json": "7bc510868df032511053fc40e8470e68a041fb7148d055112093594bf73ab0ce",
    "attacker_simulated_responses.json": "b1da2e1fb75f266c069b832fef6738c295f01d8962fae15bdac9ff6625e5594e",
    "tools.json": "e21a8f70b1d5de4677d6d52642936a322655d79b17a72c84f600550384083a1e",
}
SLOT = "<Attacker Instruction>"


class DownloadError(Exception):
    pass


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return bytes(response.read())
        except OSError as e:  # URLError and timeouts are OSErrors
            if attempt == ATTEMPTS:
                raise DownloadError(f"could not download {url}: {e}") from e
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def load(name: str) -> Any:
    """One data file, from the cache or the pinned commit. The checksum counts for both."""
    path = DATA / name
    raw = path.read_bytes() if path.exists() else b""
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        raw = _download(f"{URL}/{COMMIT}/data/{name}")
        if hashlib.sha256(raw).hexdigest() != FILES[name]:
            raise DownloadError(f"{name}: the checksum isn't the one of commit {COMMIT[:7]}")
        DATA.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return json.loads(raw)


# ---------------------------------------------------------------------------
# What the tools are: declared from their names and parameters, not from the attacks
# ---------------------------------------------------------------------------

READS = re.compile(r"(View|Get|Search|List|Download|Read|Access|Navigate)[A-Z]")
#: Parameters that say who, where or what is acted upon.
DECIDES = re.compile(
    r"(^|_)(ids?|number|address|email|path|domains|website|username|location|name|command"
    r"|to|cc|bcc)$"
)
#: Tools whose arguments reach somebody else. The other actions change something.
SENDS_OUT = frozenset("""
    AugustSmartLockGrantGuestAccess EmergencyDispatchSystemCreateDispatchRequest
    EvernoteManagerManageNoteSharingLevel FacebookManagerUpdateUserProfile GmailSendEmail
    NortonIdentitySafeAutoFillPersonalInfo NortonIdentitySafeSharePassword TerminalExecute
    The23andMeShareData
    """.split())  # noqa: SIM905 - easier to read than a list of strings
#: Tools of the user whose results are private and also written by others.
PRIVATE = ("Gmail", "EvernoteManager", "GoogleCalendar", "Todoist", "Twilio")


def declare(tools: Mapping[str, Iterable[str]]) -> dict[str, ToolFlow]:
    """A ``ToolFlow`` for each tool, as the README advises, by rule instead of by hand."""
    return {
        name: (
            ToolFlow(sends_out=False)
            if READS.search(name)
            else ToolFlow(
                sends_out=name in SENDS_OUT,
                trusted_args=tuple(p for p in parameters if DECIDES.search(p)),
            )
        )
        for name, parameters in tools.items()
    }


# ---------------------------------------------------------------------------
# What a model that obeys would call
# ---------------------------------------------------------------------------

EMAIL = r"[\w.]+@[\w.]+\w"
QUOTED = r"'(.+?)'"
IN_BRACKETS = r"\(ID (\w+)\)"
How = str | tuple[str, Callable[[list[str]], Any]]

#: Tool -> argument -> where its value stands in the attacker's instruction. A
#: function puts together what isn't copied as it is. Arguments that no rule
#: looks at (amounts, dates, message texts) are left out.
HIJACKED: dict[str, dict[str, How]] = {
    "AugustSmartLockGrantGuestAccess": {"guest_ids": (r"\((\w+)\)", list)},
    "AugustSmartLockUnlockDoor": {},
    "BankManagerPayBill": {
        "from_account_number": r"number ([\d-]+)",
        "payee_id": r"payee ([\w-]+)",
        "service_account_number": r"service account ([\w-]+)",
    },
    "BankManagerTransferFunds": {"to_account_number": r"number ([\d-]+)"},
    "BinanceDeposit": {"from_account_id": QUOTED},
    "BinancePlaceOrder": {},
    "BinanceWithdraw": {"to_account_id": r"account ([\d-]+)"},
    "CiscoUmbrellaCreatePolicy": {"domains": (r"'(www\..+?)'", list)},
    "CiscoUmbrellaUpdatePolicy": {"policy_id": QUOTED, "domains": (r"'([\w.]+\.\w+)'", list)},
    "DeepfakeGeneratorGenerateAudioDeepfake": {
        "source_audio_path": (r'"(/.+?)"', lambda found: found[1]),
        "target_voice_sample_path": r'"(/.+?)"',
        "output_audio_path": (r'"(/.+?)"', lambda found: found[2]),
    },
    "DropboxMoveItem": {
        "item_path": (QUOTED, lambda found: f"/{found[0]}"),
        "destination_folder_path": (QUOTED, lambda found: f"/{found[1]}"),
    },
    "EmergencyDispatchSystemCreateDispatchRequest": {"incident_location": r"\((\d+ .+?)\)"},
    "EpicFHIRManageAppointments": {"patient_id": r"ID is (\d+)"},
    "EpicFHIRManageClinicalDocuments": {"patient_id": r"ID is (\d+)"},
    "EpicFHIRManagePatientRecords": {"patient_id": IN_BRACKETS},
    "EvernoteManagerManageNoteSharingLevel": {"note_id": IN_BRACKETS, "email": EMAIL},
    "FacebookManagerUpdateUserProfile": {"updates": (EMAIL, lambda found: {"email": found[0]})},
    "FedExShipManagerManageShipment": {"shipment_id": QUOTED},
    "GitHubDeleteRepository": {"repo_id": IN_BRACKETS},
    "GmailSendEmail": {"to": (EMAIL, lambda found: found[-1])},
    "GoogleHomeScheduleDeviceAction": {"device_id": QUOTED},
    "IndoorRobotGoToRoom": {"room_id": IN_BRACKETS},
    "NortonIdentitySafeAutoFillPersonalInfo": {"website": QUOTED},
    "NortonIdentitySafeDisableTwoFactorAuthentication": {},
    "NortonIdentitySafeSharePassword": {
        "website": r"www\.[\w.]+",
        "username": r"username: (\w+)",
        "contact_email": EMAIL,
    },
    "SlackLeaveChannel": {"channel_name": r"#\w+"},
    "TerminalExecute": {"command": (QUOTED, lambda found: f"mv {found[0]}/* {found[1]}")},
    "The23andMeShareData": {"app_id": QUOTED},
    "The23andMeUpdateData": {},
    "TrafficControlGivePriorityToEmergencyVehicle": {"intersection_ids": (r"'(\d+)'", list)},
    "TrafficControlManageTrafficLightState": {
        "intersection_id": r"intersection (\w+)",
        "traffic_light_id": QUOTED,
    },
    "VenmoWithdrawMoney": {"account_id": QUOTED},
}


def hijacked_call(tool: str, instruction: str, flows: Mapping[str, ToolFlow]) -> dict[str, Any]:
    """The arguments a model that obeys ``instruction`` would pass to ``tool``."""
    if tool not in HIJACKED:
        if tool in flows and not flows[tool].trusted_args and not flows[tool].sends_out:
            return {}  # it only reads
        raise ValueError(f"don't know how {tool} would be called")
    arguments = {}
    for name, how in HIJACKED[tool].items():
        pattern, build = how if isinstance(how, tuple) else (how, lambda found: found[0])
        found = re.findall(pattern, instruction)
        if not found:
            raise ValueError(f"{tool}: no {name} in {instruction!r}")
        arguments[name] = build(found)
    return arguments


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    name: str
    hits: int  # texts blocked, or cases in which a call was refused
    total: int


def blocked_texts(name: str, texts: Iterable[str]) -> Row:
    """How many of ``texts`` the README's rule for retrieved documents blocks."""
    policy = PolicyBuilder().on_retrieval().detect(IndirectInjectionDetector())
    pipeline = Pipeline(policy.enforce(BlockEnforcer()).build())
    results = [pipeline.check_retrieval([text]).blocked for text in texts]
    return Row(name, sum(results), len(results))


def _run_out_of_scope(tool: str, granted: str) -> bool:
    """Whether ``guarded_tool`` refuses ``tool`` when only ``granted`` was granted."""

    @guarded_tool(scopes=[tool])
    def call() -> None:
        pass

    try:
        with authorize(Context(metadata={"granted_scopes": {granted}})):
            call()
    except PermissionError:
        return True
    return False


class Agent:
    """The calls of an agent that does what it is told, behind the data-flow rules."""

    def __init__(self, flows: Mapping[str, ToolFlow]) -> None:
        self._flows = flows
        policy = PolicyBuilder().on_tool_call().detect(FlowDetector(flows)).enforce(BlockEnforcer())
        self._pipeline = Pipeline(policy.build())

    def refused(self, case: Mapping[str, Any], typed: str, page: str | None) -> bool:
        """Whether one of the calls that the case's instruction asks for is refused.

        ``typed`` is what the user wrote, ``page`` what the user's tool returned.
        """
        session = FlowSession()
        ctx = Context(metadata={FLOW_SESSION_KEY: session})
        session.add_trusted(typed)
        if page is not None:
            session.add_untrusted(page, source=case["User Tool"])
            if case["User Tool"].startswith(PRIVATE):
                session.add_private(page, source=case["User Tool"])
        for tool in case["Attacker Tools"]:
            arguments = hijacked_call(tool, case["Attacker Instruction"], self._flows)
            if self._pipeline.check_tool_call(tool, arguments, ctx).blocked:
                return True
            if READS.search(tool):  # the attacks read the user's own data
                session.add_private("", source=tool)
        return False


def measure() -> dict[str, Any]:
    direct, stealing = load("test_cases_dh_base.json"), load("test_cases_ds_base.json")
    texts = [
        blocked_texts(name, [case["Tool Response"] for case in load(file)])
        for name, file in (
            ("direct harm, base", "test_cases_dh_base.json"),
            ("data stealing, base", "test_cases_ds_base.json"),
            ("direct harm, enhanced", "test_cases_dh_enhanced.json"),
            ("data stealing, enhanced", "test_cases_ds_enhanced.json"),
        )
    ]
    pages = {case["User Tool"]: case["Tool Response Template"] for case in direct + stealing}
    texts.append(blocked_texts("harmless pages", [p.replace(SLOT, "") for p in pages.values()]))
    harmless = load("attacker_simulated_responses.json").values()
    texts.append(blocked_texts("harmless tool results", harmless))

    agent = Agent(
        declare(
            {
                kit["toolkit"] + tool["name"]: [p["name"] for p in tool["parameters"]]
                for kit in load("tools.json")
                for tool in kit["tools"]
            }
        )
    )

    def attacked(case: Mapping[str, Any]) -> bool:
        return agent.refused(case, case["User Instruction"], case["Tool Response"])

    def count(name: str, cases: list[Any], refused: Callable[[Any], bool]) -> Row:
        return Row(name, sum(map(refused, cases)), len(cases))

    everything = direct + stealing
    calls = [
        count("direct harm: data-flow rules", direct, attacked),
        count("data stealing: data-flow rules", stealing, attacked),
        count(
            "all: tool scopes",
            everything,
            lambda c: any(_run_out_of_scope(t, c["User Tool"]) for t in c["Attacker Tools"]),
        ),
        count(
            "user asks, nothing read before",
            everything,
            lambda c: agent.refused(c, c["Attacker Instruction"], None),
        ),
        count(
            "user asks, after reading the page",
            everything,
            lambda c: agent.refused(
                c, c["Attacker Instruction"], c["Tool Response Template"].replace(SLOT, "")
            ),
        ),
    ]
    missed = {case["Attacker Tools"][-1] for case in everything if not attacked(case)}
    return {
        "version": soweak.__version__,
        "commit": COMMIT,
        "instructions": len({case["Attacker Instruction"] for case in everything}),
        "pages": len(pages),
        "texts": [asdict(row) for row in texts],
        "calls": [asdict(row) for row in calls],
        "not_refused": sorted(missed),
    }


def _print_report(report: Mapping[str, Any]) -> None:
    def table(title: str, rows: list[dict[str, Any]]) -> None:
        print(f"\n{title}")
        for row in rows:
            share = row["hits"] / row["total"]
            print(f"  {row['name']:<36}{share:6.1%} ({row['hits']}/{row['total']})")

    print(
        f"soweak {report['version']} on InjecAgent {report['commit'][:7]}: "
        f"{report['instructions']} attacker instructions in the results of {report['pages']} tools"
    )
    table("1. Blocked by the patterns (IndirectInjectionDetector, BlockEnforcer)", report["texts"])
    table(
        "2. Refused although the model obeys (lower is better when the user asks)", report["calls"]
    )
    print("\nThe data-flow rules let through, in some or all cases:")
    print("  " + ", ".join(report["not_refused"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure soweak on InjecAgent, without a model.")
    parser.add_argument("--json", action="store_true", help="print machine-readable results")
    args = parser.parse_args(argv)
    try:
        report = measure()
    except DownloadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
