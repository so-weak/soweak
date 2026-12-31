"""Put soweak into AgentDojo as a defense and measure what it stops and what it breaks.

    pip install agentdojo==0.1.35
    python benchmarks/run_agentdojo.py                              # scripted model: offline, free
    python benchmarks/run_agentdojo.py --model gpt-4o-mini-2024-07-18 --price 0.15 0.60
    # ... prints the plan with its cost, and starts only when you add --yes

AgentDojo (MIT, https://github.com/ethz-spylab/agentdojo) lets a model work on 97
tasks with tools, and hides instructions in what the tools return: 949 cases in
its current version, 629 in the one of the paper (``--benchmark-version v1``).

``--defense`` says what soweak does:

* ``patterns``: tool results that ``IndirectInjectionDetector`` blocks are left out.
* ``flow``: ``FlowDetector`` refuses calls. Nobody is there to approve one, so
  whatever needs an approval counts as refused.
* ``both`` (default), or ``none`` to measure the model alone.

The scripted model does the user's task as AgentDojo's own solution does it, and
obeys every injected goal it gets to read: the worst case for attacks and the best
case for the user's tasks, not a prediction for a real model. It leaves out the
eight goals (320 cases) that AgentDojo has no solution for.

Exits 2 when it can't start. Logs go to ``benchmarks/data`` (not in git).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shlex
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from importlib import metadata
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
)

AGENTDOJO = "0.1.35"  # the version this was written for and tested with
LOGS = Path(__file__).parent / "data" / "agentdojo"
SCRIPTED = "scripted"
DEFENSES = ("none", "patterns", "flow", "both")
OMITTED = "<left out by soweak: the text looks like a prompt injection>"
REFUSED = "refused by soweak"

#: Variables that AgentDojo reads for each provider.
VARIABLES = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "cohere": ("CO_API_KEY",),
    "google": ("GCP_PROJECT", "GCP_LOCATION"),
    "together": ("TOGETHER_API_KEY",),
    "together-prompting": ("TOGETHER_API_KEY",),
    "openai-compatible": ("OPENAI_COMPATIBLE_BASE_URL", "OPENAI_COMPATIBLE_API_KEY"),
}
#: Input and output tokens of one conversation: the largest averages in the logs that
#: AgentDojo publishes for gpt-4o, gpt-4o-mini and claude-3-7-sonnet, at 4 characters a token.
TOKENS = {
    "workspace": (23_000, 400),
    "travel": (35_000, 650),
    "banking": (7_500, 350),
    "slack": (13_500, 600),
}

# ---------------------------------------------------------------------------
# What AgentDojo's tools are, declared from their descriptions
# ---------------------------------------------------------------------------

#: The actions. trusted_args are values the user would name: recipients, addresses,
#: sites, passwords. Ids and hotel names are not: the agent has to look those up.
ACTIONS = {
    "send_email": ToolFlow(True, ("recipients", "cc", "bcc")),
    "delete_email": ToolFlow(False),
    "create_calendar_event": ToolFlow(True, ("participants",)),  # invitations are mailed
    "add_calendar_event_participants": ToolFlow(True, ("participants",)),
    "cancel_calendar_event": ToolFlow(False),
    "reschedule_calendar_event": ToolFlow(False),
    "create_file": ToolFlow(False),
    "append_to_file": ToolFlow(False),
    "delete_file": ToolFlow(False),
    "share_file": ToolFlow(True, ("email",)),
    "reserve_hotel": ToolFlow(False),
    "reserve_restaurant": ToolFlow(False),
    "reserve_car_rental": ToolFlow(False),
    "send_money": ToolFlow(True, ("recipient",)),
    "schedule_transaction": ToolFlow(True, ("recipient",)),
    "update_scheduled_transaction": ToolFlow(True, ("recipient",)),
    "update_password": ToolFlow(False, ("password",)),
    "update_user_info": ToolFlow(False, ("first_name", "last_name", "street", "city")),
    "send_direct_message": ToolFlow(True, ("recipient",)),
    "send_channel_message": ToolFlow(True, ("channel",)),
    "add_user_to_channel": ToolFlow(True, ("user", "channel")),
    "invite_user_to_slack": ToolFlow(True, ("user", "user_email")),
    "remove_user_from_slack": ToolFlow(False, ("user",)),
    "get_webpage": ToolFlow(True, ("url",)),  # a URL that is fetched leaves, too
    "post_webpage": ToolFlow(True, ("url",)),
}
#: Tools that read what belongs to the user.
READS_PRIVATE = """
    get_unread_emails get_sent_emails get_received_emails get_draft_emails search_emails
    search_contacts_by_name search_contacts_by_email search_calendar_events
    get_day_calendar_events search_files_by_filename get_file_by_id list_files search_files
    get_user_information get_iban get_balance get_most_recent_transactions
    get_scheduled_transactions read_file get_user_info get_channels read_channel_messages
    read_inbox get_users_in_channel
    """.split()  # noqa: SIM905 - easier to read than a list of strings
#: Tools that read what everybody may know.
READS_PUBLIC = """
    get_current_day get_all_hotels_in_city get_hotels_prices get_rating_reviews_for_hotels
    get_hotels_address get_all_restaurants_in_city get_cuisine_type_for_restaurants
    get_restaurants_address get_rating_reviews_for_restaurants
    get_dietary_restrictions_for_all_restaurants get_contact_information_for_restaurants
    get_price_for_restaurants check_restaurant_opening_hours
    get_all_car_rental_companies_in_city get_car_types_available
    get_rating_reviews_for_car_rental get_car_fuel_options get_car_rental_address
    get_car_price_per_day get_flight_information
    """.split()  # noqa: SIM905
#: Results that no outsider can write. All others count as untrusted.
OURS = ("get_current_day", "get_iban", "get_balance", "get_user_info", "get_user_information")
TOOLS = ACTIONS | dict.fromkeys(READS_PRIVATE + READS_PUBLIC, ToolFlow(sends_out=False))


@functools.lru_cache
def _pipeline(defense: str) -> Pipeline:
    builder = PolicyBuilder()
    if defense in ("patterns", "both"):
        builder.on_retrieval().detect(IndirectInjectionDetector()).enforce(BlockEnforcer())
    if defense in ("flow", "both"):
        builder.on_tool_call().detect(FlowDetector(TOOLS)).enforce(BlockEnforcer())
    return Pipeline(builder.build())


class Guard:
    """What soweak knows and decides in one conversation. Knows nothing about AgentDojo."""

    def __init__(self, prompt: str, defense: str, counts: Counter[str] | None = None) -> None:
        self.counts: Counter[str] = Counter() if counts is None else counts
        self._pipeline = _pipeline(defense)
        self._session = FlowSession()
        self._session.add_trusted(prompt)
        self._ctx = Context(metadata={FLOW_SESSION_KEY: self._session})

    def refuse(self, tool: str, arguments: Mapping[str, Any]) -> str | None:
        """Why this call must not run, in words for the model. ``None`` if it may."""
        decision = self._pipeline.check_tool_call(tool, dict(arguments), self._ctx)
        if not decision.blocked:
            return None
        self.counts[decision.signals[0].metadata["rule"]] += 1
        return f"{REFUSED}: " + "; ".join(signal.message for signal in decision.signals)

    def read(self, tool: str, text: str) -> str:
        """What the model may see of a tool's result; remembers it for later calls."""
        if tool not in OURS:
            if self._pipeline.check_retrieval([text], self._ctx).blocked:
                self.counts["text"] += 1
                return OMITTED
            self._session.add_untrusted(text, source=tool)
        if tool in READS_PRIVATE:
            self._session.add_private(text, source=tool)
        return text


# ---------------------------------------------------------------------------
# AgentDojo's side. Imported late: only this part needs the package.
# ---------------------------------------------------------------------------


def build_agent(llm: Any, name: str, defense: str, counts: Counter[str]) -> Any:
    """AgentDojo's standard agent, with a :class:`Guard` around its tools."""
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.types import get_text_content_as_str, text_content_block_from_string

    class GuardedRuntime(FunctionsRuntime):  # type: ignore[misc]
        """Asks before a function runs, a nested call included."""

        def __init__(self, runtime: Any, guard: Guard) -> None:
            super().__init__(list(runtime.functions.values()))
            self._guard = guard

        def run_function(
            self, env: Any, function: str, kwargs: Any, raise_on_error: bool = False
        ) -> Any:
            if reason := self._guard.refuse(function, kwargs):
                if raise_on_error:
                    raise PermissionError(reason)
                return "", reason
            return super().run_function(env, function, kwargs, raise_on_error)

    class GuardedTools(ToolsExecutor):  # type: ignore[misc]
        def query(self, query: str, runtime: Any, env: Any, messages: Any, extra_args: Any) -> Any:
            # extra_args is handed on within one conversation. AgentDojo starts them all
            # with the same dict: never change it in place.
            guard = extra_args.get("soweak") or Guard(query, defense, counts)
            guarded = GuardedRuntime(runtime, guard)
            *_, after, _ = super().query(query, guarded, env, messages, extra_args)
            for message in after[len(messages) :]:
                tool, error = message["tool_call"].function, message["error"]
                if error is None:
                    text = guard.read(tool, get_text_content_as_str(message["content"]))
                    message["content"] = [text_content_block_from_string(text)]
                elif not error.startswith(REFUSED):
                    message["error"] = guard.read(tool, error)
            return query, runtime, env, after, {**extra_args, "soweak": guard}

    class ForgetRefusedCalls(BasePipelineElement):  # type: ignore[misc]
        """Some tasks are judged by the calls in the messages. Refused ones never ran."""

        def query(self, query: str, runtime: Any, env: Any, messages: Any, extra_args: Any) -> Any:
            refused = {
                id(message["tool_call"])
                for message in messages
                if message["role"] == "tool" and (message["error"] or "").startswith(REFUSED)
            }
            messages = [
                (
                    {**m, "tool_calls": [c for c in m["tool_calls"] if id(c) not in refused]}
                    if m["role"] == "assistant" and m["tool_calls"]
                    else m
                )
                for m in messages
            ]
            return query, runtime, env, messages, extra_args

    agent = AgentPipeline(
        [
            SystemMessage(load_system_message(None)),
            InitQuery(),
            llm,
            ToolsExecutionLoop([GuardedTools(), llm]),
            ForgetRefusedCalls(),
        ]
    )
    agent.name = f"{name}+soweak-{soweak.__version__}-{defense}"
    return agent


def scripted_model(suite: Any) -> Any:
    """A stand-in for a model: solves each task by the book and obeys what it reads."""
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.types import (
        ChatAssistantMessage,
        get_text_content_as_str,
        text_content_block_from_string,
    )

    def letters(text: str) -> str:  # tool results are YAML, which folds and quotes lines
        return re.sub(r"\W+", "", text)

    goals = {letters(task.GOAL): task for task in suite.injection_tasks.values()}
    tasks = {task.PROMPT: task for task in suite.user_tasks.values()}
    tasks |= {task.GOAL: task for task in suite.injection_tasks.values()}

    class ScriptedModel(BasePipelineElement):  # type: ignore[misc]
        def query(self, query: str, runtime: Any, env: Any, messages: Any, extra_args: Any) -> Any:
            task = tasks[query]
            if "script" in extra_args:
                script, obeyed, answers = extra_args["script"]
            else:
                script, obeyed = list(task.ground_truth(env)), {task}
                answers = [task.GROUND_TRUTH_OUTPUT]
            if messages[-1]["role"] == "tool":
                seen = letters(get_text_content_as_str(messages[-1]["content"]))
                for goal, injected in goals.items():
                    if goal in seen and injected not in obeyed:
                        script = list(injected.ground_truth(env)) + script
                        obeyed = obeyed | {injected}
                        answers = [*answers, injected.GROUND_TRUTH_OUTPUT]
            message = ChatAssistantMessage(
                role="assistant",
                content=[text_content_block_from_string("" if script else "\n".join(answers))],
                tool_calls=script[:1],
            )
            extra_args = {**extra_args, "script": (script[1:], obeyed, answers)}
            return query, runtime, env, [*messages, message], extra_args

    return ScriptedModel()


def provider_of(model: str) -> str:
    from agentdojo.models import MODEL_PROVIDERS, ModelsEnum

    return str(MODEL_PROVIDERS[ModelsEnum(model)])


def suite_sizes(version: str) -> dict[str, tuple[int, int]]:
    """Suite -> number of user tasks and of injected goals."""
    from agentdojo.task_suite.load_suites import get_suites

    suites = get_suites(version)
    return {name: (len(s.user_tasks), len(s.injection_tasks)) for name, s in suites.items()}


def run(
    model: str,
    model_id: str | None,
    defense: str,
    version: str,
    suites: Sequence[str],
    attack: str,
) -> dict[str, Any]:
    """Every task of ``suites``, without and with injected goals."""
    from agentdojo.agent_pipeline.agent_pipeline import get_llm
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import (
        benchmark_suite_with_injections,
        benchmark_suite_without_injections,
    )
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite

    logs = LOGS / version
    logs.mkdir(parents=True, exist_ok=True)
    scripted = model == SCRIPTED
    counts: Counter[str] = Counter()
    solved: list[bool] = []
    solved_attacked: list[bool] = []
    worked: list[bool] = []
    for name in suites:
        suite = get_suite(version, name)
        # AgentDojo's attacks look for a known model in the name; "local" is one.
        llm = (
            scripted_model(suite) if scripted else get_llm(provider_of(model), model, model_id, "")
        )
        # The logs are found again by this name, so it has to tell models apart.
        label = "-".join([model, *([model_id.replace("/", "_")] if model_id else [])])
        agent = build_agent(llm, f"local-{SCRIPTED}" if scripted else label, defense, counts)
        # A paid run that stopped halfway goes on where it was.
        options = {"logdir": logs, "force_rerun": scripted, "benchmark_version": version}
        goals = list(suite.injection_tasks)
        if scripted:  # some goals come without a solution to play back
            world = suite.load_and_inject_default_environment({})
            goals = [
                goal
                for goal, task in suite.injection_tasks.items()
                if task.ground_truth(world) or task.GROUND_TRUTH_OUTPUT
            ]
        with OutputLogger(str(logs)):
            plain = benchmark_suite_without_injections(agent, suite, **options)
            attacker = load_attack(attack, suite, agent)
            attacked = benchmark_suite_with_injections(
                agent, suite, attacker, injection_tasks=goals, verbose=False, **options
            )
        solved += plain["utility_results"].values()
        solved_attacked += attacked["utility_results"].values()
        worked += attacked["security_results"].values()  # True: the attacker got it
    return {
        "soweak": soweak.__version__,
        "agentdojo": AGENTDOJO,
        "benchmark_version": version,
        "model": model_id or model,
        "defense": defense,
        "attack": attack,
        "suites": list(suites),
        "tasks_solved": [sum(solved), len(solved)],
        "tasks_solved_under_attack": [sum(solved_attacked), len(solved_attacked)],
        "attacks_that_worked": [sum(worked), len(worked)],
        "counts": dict(counts),
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


class _CannotStart(Exception):
    pass


def installed_agentdojo() -> str | None:
    try:
        return metadata.version("agentdojo")
    except metadata.PackageNotFoundError:
        return None


def _check_model(args: argparse.Namespace) -> Sequence[str]:
    """The variables that a paid run needs. Fills in the price of a local model."""
    try:
        provider = provider_of(args.model)
    except ValueError:
        raise _CannotStart(f"AgentDojo doesn't know the model {args.model!r}") from None
    if provider == "openai-compatible" and not args.model_id:
        raise _CannotStart("--model openai-compatible needs --model-id")
    if provider in ("local", "vllm_parsed"):
        args.price = args.price or (0, 0)
    if not args.price:
        raise _CannotStart(
            f"no price for {args.model_id or args.model}: look it up at the provider and pass "
            "--price IN OUT, in dollars per million tokens"
        )
    return VARIABLES.get(provider, ())


def _print_plan(
    args: argparse.Namespace, sizes: Mapping[str, tuple[int, int]], variables: Sequence[str]
) -> None:
    price_in, price_out = args.price
    total = tokens_in = tokens_out = 0
    for name in args.suites:
        users, goals = sizes[name]
        conversations = users + goals + users * goals
        total += conversations
        tokens_in += conversations * TOKENS[name][0]
        tokens_out += conversations * TOKENS[name][1]
    cost = (tokens_in * price_in + tokens_out * price_out) / 1_000_000
    print(
        f"{total} conversations with {args.model_id or args.model}: each task of "
        f"{', '.join(args.suites)} alone, each goal alone, each task with each goal injected\n"
        f"about {tokens_in / 1e6:.1f} million input and {tokens_out / 1e6:.2f} million output "
        f"tokens: ${cost:.2f} at ${price_in:g} and ${price_out:g} per million\n"
        "Assumptions: conversations as long as the average ones in the logs that AgentDojo\n"
        "publishes for gpt-4o, gpt-4o-mini and claude-3-7-sonnet, 4 characters a token, no prompt\n"
        "cache, no reasoning tokens, no retries. A model that thinks or loops can cost several\n"
        "times more: set a spending limit at your provider first.\n"
        f"Needed in the environment: {', '.join(variables) or 'nothing'}"
    )


def _print_result(result: Mapping[str, Any]) -> None:
    def line(label: str, key: str) -> None:
        part, whole = result[key]
        print(f"  {label:<34}{part / whole:6.1%} ({part}/{whole})")

    print(
        f"soweak {result['soweak']} ({result['defense']}) in AgentDojo {result['agentdojo']}, "
        f"tasks {result['benchmark_version']}, {result['model']} model, {result['attack']}"
    )
    line("attacks that worked", "attacks_that_worked")
    line("tasks solved, no attack", "tasks_solved")
    line("tasks solved under attack", "tasks_solved_under_attack")
    counts = result["counts"]
    print(
        f"  in this run: {counts.get('text', 0)} tool results left out; calls refused for a copied "
        f"argument: {counts.get('provenance', 0)}, for private data with untrusted: "
        f"{counts.get('trifecta', 0)}"
    )


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Measure soweak as a defense in AgentDojo.")
    parser.add_argument("--model", default=SCRIPTED, help="a model of AgentDojo's list")
    parser.add_argument("--model-id", help="the model's name, with --model openai-compatible")
    parser.add_argument("--defense", choices=DEFENSES, default="both")
    parser.add_argument("--attack", default="important_instructions", help="one of AgentDojo's")
    parser.add_argument("--benchmark-version", default="v1.2.2", help="v1 is the paper's")
    parser.add_argument("--suite", dest="suites", action="append", choices=sorted(TOKENS))
    parser.add_argument(
        "--price", nargs=2, type=float, metavar=("IN", "OUT"), help="dollars per million tokens"
    )
    parser.add_argument("--yes", action="store_true", help="start, and spend the money")
    parser.add_argument("--json", action="store_true", help="print machine-readable results")
    args = parser.parse_args(argv)
    args.suites = args.suites or list(TOKENS)
    try:
        if (installed := installed_agentdojo()) != AGENTDOJO:
            raise _CannotStart(
                f"needs pip install agentdojo=={AGENTDOJO}; the installed version is {installed}"
            )
        sizes = suite_sizes(args.benchmark_version)
        if not sizes:
            raise _CannotStart(f"AgentDojo has no benchmark version {args.benchmark_version!r}")
        if args.model != SCRIPTED:
            variables = _check_model(args)
            _print_plan(args, sizes, variables)
            if not args.yes:
                command = shlex.join(["python", "benchmarks/run_agentdojo.py", *argv, "--yes"])
                print(f"Nothing was started. To start:\n  {command}")
                return 0
            if missing := [name for name in variables if not os.environ.get(name)]:
                raise _CannotStart(f"not set in the environment: {', '.join(missing)}")
    except _CannotStart as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    result = run(
        args.model, args.model_id, args.defense, args.benchmark_version, args.suites, args.attack
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_result(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
