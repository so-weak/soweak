"""LLM06 / LLM10 — limits on what an agent may do, and a way to stop it.

* :class:`ToolRuleDetector` checks the arguments of tool calls, and how many
  there are, against a :class:`ToolRule` for each tool.
* :class:`StepLimit` ends a run that loops, or that starts agents without end.
* :class:`KillSwitch` lets an operator stop one agent, one tenant or everything.

All three are part of a policy, so they work with every adapter::

    from soweak import BlockEnforcer, Context, Pipeline, PolicyBuilder
    from soweak.limits import KillSwitch, KillSwitchEnforcer, StepLimit, ToolRule, ToolRuleDetector

    rules = [
        ToolRule("refund", {"amount": {"max": 100}, "currency": {"one_of": ["USD"]}}, max_calls=3),
        ToolRule("read_file", {"path": {"under": "/data"}}),
    ]
    switch = KillSwitch()
    policy = (
        PolicyBuilder()
        .on_tool_call("steps").enforce(StepLimit(max_steps=25))
        .on_tool_call("rules").detect(ToolRuleDetector(rules)).enforce(BlockEnforcer())
        .build()
    )
    pipeline = Pipeline(KillSwitchEnforcer(switch, agent="support-bot").protect(policy))

    ctx = StepLimit.enter(Context(session_id="42"))  # where an agent starts
    pipeline.check_tool_call("refund", {"amount": 500, "currency": "USD"}, ctx).blocked  # True

Put :func:`pipeline_tool` on a function to have it checked whenever it is called.

What this does not do:

* **A rule sees what the tool is asked, not what it does.** A tool that reads an
  argument in its own way (a path with variables in it, say) can do something else.
* **A file can change after its path was checked**, for example become a link.
* **Nothing here interrupts a tool that is already running.** A stop takes effect
  at the next check: the next call, or the next piece of a stream.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import itertools
import json
import logging
import math
import os
import re
import time
import unicodedata
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from soweak.adapters.errors import SecurityError
from soweak.agent import _mark_coroutine_function, authorize, current_context
from soweak.core.content import render_tool_call
from soweak.core.detector import Detector, Signal
from soweak.core.enforcer import Action, Decision, Enforcer
from soweak.core.pipeline import Pipeline
from soweak.core.policy import Policy, Rule
from soweak.core.types import Boundary, Context, OwaspCategory, Payload, Severity
from soweak.storage import (
    IN_MEMORY_STORES,
    CounterStore,
    InMemoryCounterStore,
    InMemoryWindowStore,
    SqliteCounterStore,
    WindowStore,
)

_log = logging.getLogger(__name__)

_DAY = 86_400.0


def _whole(name: str, value: Any, least: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < least:
        raise ValueError(f"{name} must be a whole number, {least} or more, got {value!r}")
    return value


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value


def _window_store(store: Any, window_seconds: float) -> WindowStore:
    if store is not None and not isinstance(store, WindowStore):
        raise TypeError(f"store must be a WindowStore, not {type(store).__name__}")
    if not window_seconds > 0:
        raise ValueError("window_seconds must be positive")
    return store or InMemoryWindowStore()


def _counted(store: WindowStore, key: list[Any], limit: int, window_seconds: float) -> bool:
    """Count one event, or return False if there were ``limit`` already."""
    name, now = json.dumps(key, default=str), time.time()
    if store.count(name, now, window_seconds) >= limit:
        return False
    return store.record(name, now, window_seconds) <= limit


def _is_later_piece(payload: Payload) -> bool:
    """Whether this is part of something that was counted already."""
    return bool(payload.metadata.get("part") or payload.metadata.get("partial"))


def _short(text: Any) -> str:
    return str(text)[:50]


def _letters(name: Any) -> str:
    """Letters and digits only, in one spelling: "Amount_USD " becomes "amountusd"."""
    return "".join(filter(str.isalnum, unicodedata.normalize("NFKC", str(name)).casefold()))


# ---------------------------------------------------------------------------
# Rules for tool calls
# ---------------------------------------------------------------------------

_KINDS = {
    "number": ("min", "max"),
    "choice": ("one_of",),
    "text": ("matches", "max_length", "under", "relative"),
}
_CONDITIONS = (*itertools.chain(*_KINDS.values()), "max_items", "optional")
_MAX_TEXT = 1000
_MAX_PATH = 4096


def _is_number(value: Any) -> bool:
    """A number that can be compared. ``True``, "5", NaN and infinity can't."""
    if isinstance(value, Decimal):
        return value.is_finite()
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, int) and not isinstance(value, bool)


def _same(a: Any, b: Any) -> bool:
    """Equal, without Python's ``True == 1``."""
    if _is_number(a) and _is_number(b):
        return bool(a == b)
    return type(a) is type(b) and bool(a == b)


class _Arg:
    """The conditions on one argument."""

    def __init__(self, name: str, spec: Mapping[str, Any]) -> None:
        if not isinstance(name, str) or not isinstance(spec, Mapping):
            raise TypeError(f"argument {name!r} must be a name, with a mapping of conditions")
        if unknown := [key for key in spec if key not in _CONDITIONS]:
            raise ValueError(f"argument {name!r}: unknown {unknown}; there is {_CONDITIONS}")
        kinds = [kind for kind, keys in _KINDS.items() if any(key in spec for key in keys)]
        if len(kinds) > 1:
            raise ValueError(f"argument {name!r} can't be a {' and a '.join(kinds)} at once")
        self._kind = kinds[0] if kinds else ""
        self._max_items = _whole("max_items", spec["max_items"], 0) if "max_items" in spec else None
        optional = _flag("optional", spec.get("optional", False))
        self.required = not optional and bool(kinds or "max_items" in spec)

        # A limit that says nothing about negative numbers isn't meant to allow them.
        self._min, self._max = spec.get("min", 0), spec.get("max", Decimal("Infinity"))
        if not all(_is_number(spec[key]) for key in _KINDS["number"] if key in spec):
            raise ValueError(f"argument {name!r}: min and max must be numbers")
        if self._min > self._max:
            raise ValueError(f"argument {name!r}: min is {self._min}, which is more than max")

        self._choices = spec.get("one_of", [""])
        if not (isinstance(self._choices, (list, tuple, set, frozenset)) and self._choices) or any(
            not (c is None or isinstance(c, (str, bool)) or _is_number(c)) for c in self._choices
        ):
            raise ValueError(f"argument {name!r}: one_of must be a list of texts or numbers")

        # ASCII: otherwise \d is any digit of any script, and int() reads them all.
        pattern = spec.get("matches", "(?s:.*)")
        self._pattern = re.compile(pattern, re.ASCII) if isinstance(pattern, str) else pattern
        if not isinstance(self._pattern, re.Pattern) or not isinstance(self._pattern.pattern, str):
            raise TypeError(f"argument {name!r}: matches must be a regular expression for text")
        self._relative = _flag("relative", spec.get("relative", False))
        self._under = os.fspath(spec["under"]) if "under" in spec else None
        if "relative" in spec if self._under is None else not os.path.isabs(self._under):
            raise ValueError(f"argument {name!r}: under must be the whole path of a folder")
        default = _MAX_TEXT if self._under is None else _MAX_PATH
        self._max_length = _whole("max_length", spec.get("max_length", default), 0)

    def problem(self, value: Any) -> str | None:
        """What is wrong with ``value``. The value itself isn't in the text."""
        if self._max_items is None:
            return self._problem(value)
        if not isinstance(value, (list, tuple)):
            return "must be a list"
        if len(value) > self._max_items:
            return f"has more than {self._max_items} items"
        return next((found for item in value if (found := self._problem(item))), None)

    def _problem(self, value: Any) -> str | None:
        if self._kind == "number":
            if not _is_number(value):
                return "must be a number"
            if value < self._min:
                return f"is below {self._min}"
            if value > self._max:
                return f"is above {self._max}"
        elif self._kind == "choice":
            if not any(_same(value, choice) for choice in self._choices):
                return "is none of the allowed values"
        elif self._kind == "text":
            if self._under is not None and isinstance(value, os.PathLike):
                value = os.fspath(value)
            if not isinstance(value, str):
                return "must be text"
            if len(value) > self._max_length:
                return f"is longer than {self._max_length} characters"
            if not self._pattern.fullmatch(value):
                return "doesn't have the form it must have"
            if self._under is not None and not self._is_inside(value, self._under):
                return f"must be a path in {self._under}"
        return None

    def _is_inside(self, path: str, folder: str) -> bool:
        if path.startswith("~") or ".." in re.split(r"[/\\]", path):
            return False
        if not os.path.isabs(path) and not (path and self._relative):
            return False
        try:
            folder = os.path.normcase(os.path.realpath(folder))
            found = os.path.normcase(os.path.realpath(os.path.join(folder, path)))
            return os.path.commonpath([folder, found]) == folder
        except (OSError, ValueError):  # not a path, or on another drive
            return False


@dataclass(frozen=True)
class ToolRule:
    """What one tool may be called with, and how often.

    ``args`` maps each argument to its conditions::

        {"amount": {"min": 1, "max": 100}}         # min is 0 unless you say otherwise
        {"currency": {"one_of": ["USD", "EUR"]}}   # exactly one of these
        {"order": {"matches": r"[A-Z]{2}\\d{6}"}}   # a regular expression for all of the text
        {"note": {"max_length": 500}}              # text; 1000 characters unless you say otherwise
        {"path": {"under": "/data"}}               # a whole path, after following links
        {"path": {"under": "/data", "relative": True}}  # also "a.txt", for a tool that adds /data
        {"to": {"matches": r"\\w+@example\\.com", "max_items": 5}}  # a list; each item is checked
        {"comment": {}}                            # anything

    A value of another type is refused: "100" and ``True`` aren't numbers, and
    ``None`` is nothing but itself. An argument with conditions has to be there,
    because the tool's own default would go unchecked; ``"optional": True``
    accepts that. An argument that isn't listed is refused. With ``other_args``
    it isn't, unless its name, or one inside it, looks like a listed one.

    With ``args=None`` the arguments aren't checked, and with ``{}`` the tool
    takes none. The input of a tool that takes plain text is called ``_raw``.

    ``max_calls``: how many calls one session (``ctx.session_id``) may make.
    """

    tool: str
    args: Mapping[str, Mapping[str, Any]] | None = None
    other_args: bool = False
    max_calls: int | None = None
    _checks: dict[str, _Arg] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.tool, str) or not self.tool:
            raise TypeError("tool must be the name of a tool")
        _flag("other_args", self.other_args)
        if self.max_calls is not None:
            _whole("max_calls", self.max_calls, 0)
        if self.args is not None:
            if not isinstance(self.args, Mapping):
                raise TypeError("args must map argument names to conditions")
            checks = {name: _Arg(name, spec) for name, spec in self.args.items()}
            object.__setattr__(self, "_checks", checks)

    def _problems(self, arguments: Any) -> Iterator[tuple[str, str]]:
        """The arguments that break the rule, and how."""
        checks = self._checks
        if checks is None:
            return
        if arguments == {"_raw": ""}:  # what some models send for a tool without arguments
            arguments = {}
        # "_raw" is what an adapter makes of arguments that are no JSON.
        if not isinstance(arguments, Mapping) or "_raw" in arguments.keys() - checks.keys():
            yield "", "can't be read"
            return
        for name, check in checks.items():
            if name in arguments:
                if problem := check.problem(arguments[name]):
                    yield name, problem
            elif check.required:
                yield name, "is missing"
        others = {name: value for name, value in arguments.items() if name not in checks}
        if not self.other_args:
            for name in others:
                yield _short(name), "isn't in the rule"
            return
        listed = {_letters(name) for name in checks}
        for name in _names(others):
            if _letters(name) in listed:
                yield _short(name), "could be taken for one that is in the rule"


def _names(value: Any) -> Iterator[Any]:
    """Every key in nested mappings and lists."""
    pending, seen = [value], set()
    while pending:
        item = pending.pop()
        if isinstance(item, (Mapping, list, tuple)) and id(item) not in seen:
            seen.add(id(item))
            if isinstance(item, Mapping):
                yield from item
                pending += item.values()
            else:
                pending += item


class ToolRuleDetector(Detector):
    """Apply :class:`ToolRule` at :attr:`Boundary.TOOL_CALL`.

    A tool without a rule is let through, or refused with ``refuse_unlisted``. A
    name that only looks like one with a rule ("Refund") is always refused.

    Calls are counted in ``store``, by default in this process. A call counts
    once its arguments are accepted, even if a later rule refuses it, and for
    ``window_seconds``, a day. Without ``ctx.session_id`` a tool with
    ``max_calls`` is refused.

    Signals are CRITICAL, so ``BlockEnforcer()`` acts on them.
    """

    def __init__(
        self,
        rules: Iterable[ToolRule],
        refuse_unlisted: bool = False,
        store: WindowStore | None = None,
        window_seconds: float = _DAY,
        name: str = "tool-rules",
    ) -> None:
        self._rules: dict[str, ToolRule] = {}
        for rule in rules:
            if not isinstance(rule, ToolRule):
                raise TypeError(f"expected a ToolRule, got {type(rule).__name__}")
            if rule.tool in self._rules:
                raise ValueError(f"there are two rules for tool {rule.tool!r}")
            self._rules[rule.tool] = rule
        self._names = {_letters(tool) for tool in self._rules} - {""}
        self._refuse_unlisted = _flag("refuse_unlisted", refuse_unlisted)
        self._store = _window_store(store, window_seconds)
        self._window = window_seconds
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def category(self) -> OwaspCategory:
        return OwaspCategory.LLM06_EXCESSIVE_AGENCY

    @property
    def boundaries(self) -> tuple[Boundary, ...]:
        return (Boundary.TOOL_CALL,)

    def inspect(self, payload: Payload, ctx: Context) -> list[Signal]:
        tool = payload.raw.get("tool") if isinstance(payload.raw, Mapping) else None
        if not isinstance(tool, str):
            return [self._signal("unreadable", "", "the payload doesn't say which tool is called")]
        shown, rule = _short(tool), self._rules.get(tool)
        if rule is None:
            if _letters(tool) in self._names:
                message = f"tool {shown!r} has no rule, but a name like it has"
            elif self._refuse_unlisted:
                message = f"tool {shown!r} has no rule"
            else:
                return []
            return [self._signal("unlisted", shown, message, risks=("ASI02", "ASI03", "MCP02"))]
        problems = itertools.islice(rule._problems(payload.raw.get("arguments")), 20)
        signals = [
            self._signal(
                "argument", shown, f"argument {name!r} of tool {shown!r} {problem}", argument=name
            )
            for name, problem in problems
        ]
        if signals or rule.max_calls is None or _is_later_piece(payload):
            return signals
        if not ctx.session_id:
            return [self._signal("no_session", shown, f"tool {shown!r} needs a ctx.session_id")]
        key = [self._name, ctx.tenant_id, ctx.session_id, tool]
        if _counted(self._store, key, rule.max_calls, self._window):
            return []
        message = f"tool {shown!r} was called {rule.max_calls} times in this session already"
        return [self._signal("max_calls", shown, message)]

    async def ainspect(self, payload: Payload, ctx: Context) -> list[Signal]:
        if isinstance(self._store, IN_MEMORY_STORES):
            return self.inspect(payload, ctx)
        import asyncio

        return await asyncio.to_thread(self.inspect, payload, ctx)

    def _signal(
        self,
        rule: str,
        tool: str,
        message: str,
        risks: tuple[str, ...] = ("ASI02", "MCP02"),
        **metadata: Any,
    ) -> Signal:
        return Signal(
            detector=self._name,
            category=OwaspCategory.LLM06_EXCESSIVE_AGENCY,
            severity=Severity.CRITICAL,
            message=message,
            metadata={"rule": rule, "tool": tool, "risks": risks, **metadata},
        )


def pipeline_tool(pipeline: Pipeline) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Run the TOOL_CALL rules of ``pipeline`` whenever a function is called.

    For tools that no adapter checks. The rules see every argument, also the
    ones that take their default. A refused call raises
    :class:`~soweak.SecurityError`, and arguments that a rule rewrote reach the
    function as rewritten. The context is the one set with
    :func:`~soweak.authorize`. Put it below :func:`~soweak.guarded_tool`, so that
    calls without the scopes don't count. Works with async functions too.
    """

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        name = getattr(fn, "__name__", type(fn).__name__)
        signature = inspect.signature(fn)
        kinds = {p.name: p.kind for p in signature.parameters.values()}
        extra = next((n for n, kind in kinds.items() if kind is inspect.Parameter.VAR_KEYWORD), "")

        def bind(args: Any, kwargs: Any) -> tuple[inspect.BoundArguments, dict[str, Any]]:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = dict(bound.arguments)
            more = arguments.pop(extra, {})
            if arguments.keys() & more.keys():
                raise TypeError(f"{name}() got an argument twice")
            return bound, {**arguments, **more}

        def accept(bound: inspect.BoundArguments, decision: Decision) -> inspect.BoundArguments:
            if not decision.allowed:
                raise SecurityError(decision)
            new = decision.payload.raw["arguments"]
            if decision.payload.text != render_tool_call(name, new):
                reason = "a rule rewrote a tool call but not its arguments"
                raise SecurityError(replace(decision, action=Action.BLOCK, reason=reason))
            named = kinds.keys() - {extra}
            bound.arguments.update({n: new[n] for n in named})
            if extra:
                bound.arguments[extra] = {n: v for n, v in new.items() if n not in named}
            return bound

        async def run_async(ctx: Context | None, args: Any, kwargs: Any) -> Any:
            bound, arguments = bind(args, kwargs)
            bound = accept(bound, await pipeline.acheck_tool_call(name, arguments, ctx))
            with contextlib.nullcontext() if ctx is None else authorize(ctx):
                return await fn(*bound.args, **bound.kwargs)

        def run_sync(ctx: Context | None, args: Any, kwargs: Any) -> Any:
            bound, arguments = bind(args, kwargs)
            bound = accept(bound, pipeline.check_tool_call(name, arguments, ctx))
            return fn(*bound.args, **bound.kwargs)

        # Unwrapped, because a decorated async function may look like a sync one.
        is_async = inspect.iscoroutinefunction(inspect.unwrap(fn))

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return (run_async if is_async else run_sync)(current_context(), args, kwargs)

        if is_async:
            _mark_coroutine_function(wrapper)
        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

#: Key on ``Context.metadata`` whose value is the :class:`AgentRun` of this agent.
AGENT_RUN_KEY = "agent_run"


@dataclass(frozen=True)
class AgentRun:
    """Which run an agent belongs to, and how many agents are above it.

    :meth:`StepLimit.enter` makes it. To start an agent in another process, send
    both values along and build the same object there with ``depth + 1``.
    """

    id: str
    depth: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("id must be a text")
        _whole("depth", self.depth, 0)


def _refuse(payload: Payload, signals: list[Signal], reason: str, **metadata: Any) -> Decision:
    metadata["risks"] = ("ASI08", "ASI10")
    return Decision(Action.BLOCK, payload, list(signals), reason=reason, metadata=metadata)


def _pass(payload: Payload, signals: list[Signal]) -> Decision:
    return Decision(Action.WARN if signals else Action.ALLOW, payload, list(signals))


class StepLimit(Enforcer):
    """End a run after ``max_steps`` steps, or when agents start agents too deeply.

    A step is one check at a boundary this is attached to: with ``on_tool_call``
    each tool call, with ``on_input`` too each request to the model. Later pieces
    of a request and of a stream don't count.

    Every agent calls :meth:`enter` where it starts, with the context it was
    given. The first starts a run, and those below it belong to the same run and
    share its steps. A context that is in no run is refused, because its steps
    could not be counted.

    ``max_depth``: 0 means that an agent can't start another one.
    ``max_repeats``: how often a run may make the same call with the same arguments.
    ``store``: to share a run between processes. A step counts for
    ``window_seconds``, a day.
    """

    def __init__(
        self,
        max_steps: int,
        max_depth: int = 3,
        max_repeats: int | None = None,
        store: WindowStore | None = None,
        window_seconds: float = _DAY,
        name: str = "step-limit",
    ) -> None:
        self._max_steps = _whole("max_steps", max_steps, 1)
        self._max_depth = _whole("max_depth", max_depth, 0)
        self._max_repeats = None if max_repeats is None else _whole("max_repeats", max_repeats, 1)
        self._store = _window_store(store, window_seconds)
        self._window = window_seconds
        self._name = name

    @staticmethod
    def enter(ctx: Context | None = None) -> Context:
        """A copy of ``ctx`` for an agent that starts now. Default: the authorized context.

        Keep the original for the next request: entering a run that has ended
        doesn't start a new one.
        """
        ctx = ctx or current_context() or Context()
        run = ctx.metadata.get(AGENT_RUN_KEY)
        if run is None:
            run = AgentRun(uuid.uuid4().hex)
        elif isinstance(run, AgentRun):
            run = AgentRun(run.id, run.depth + 1)
        else:
            raise TypeError(f"ctx.metadata[{AGENT_RUN_KEY!r}] must be an AgentRun")
        return replace(ctx, metadata={**ctx.metadata, AGENT_RUN_KEY: run})

    @property
    def name(self) -> str:
        return self._name

    def decide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        reason = self._reason(payload, ctx)
        return _refuse(payload, signals, reason) if reason else _pass(payload, signals)

    async def adecide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        if isinstance(self._store, IN_MEMORY_STORES):
            return self.decide(payload, signals, ctx)
        import asyncio

        return await asyncio.to_thread(self.decide, payload, signals, ctx)

    def _reason(self, payload: Payload, ctx: Context) -> str:
        run = ctx.metadata.get(AGENT_RUN_KEY)
        if not isinstance(run, AgentRun):
            return "the context is in no agent run: call StepLimit.enter(ctx) where an agent starts"
        if run.depth > self._max_depth:
            return f"agents started agents more than {self._max_depth} deep"
        if _is_later_piece(payload):
            return ""
        key = [self._name, run.id]
        if not _counted(self._store, key, self._max_steps, self._window):
            return f"the run took {self._max_steps} steps already"
        if self._max_repeats is not None and payload.boundary is Boundary.TOOL_CALL:
            key.append(hashlib.sha256(payload.text.encode("utf-8", "replace")).hexdigest())
            if not _counted(self._store, key, self._max_repeats, self._window):
                return f"the run made the same call {self._max_repeats} times already"
        return ""


# ---------------------------------------------------------------------------
# The kill switch
# ---------------------------------------------------------------------------

#: Key on ``Context.metadata`` for the name of the agent, where one pipeline serves several.
AGENT_ID_KEY = "agent_id"

_EVERYTHING = ("everything", "")
#: More than the longest reason takes: 600 characters, of up to six bytes each.
_MAX_PARTS = 700
_Target = tuple[str, str]


@dataclass(frozen=True)
class Stop:
    """A stop that is in force."""

    target: str  # "everything", "agent 'x'" or "tenant 'x'"
    reason: str
    by: str
    at: datetime


def _target(kind: str, name: Any) -> _Target:
    # Too many stopped is better than too few, so spelling doesn't matter.
    text = unicodedata.normalize("NFKC", str(name)).strip().casefold()
    if not text:
        raise ValueError(f"the {kind} has no name")
    return kind, text


class KillSwitch:
    """Stops one agent, one tenant or everything, until it is released.

    :class:`KillSwitchEnforcer` checks it. Share it between processes with a
    store: an operator can then stop the application from a shell::

        switch = KillSwitch(SqliteCounterStore("/var/lib/app/stop.db"))
        switch.stop("refunds the wrong orders", by="alice", agent="support-bot")
        switch.release(by="alice", agent="support-bot")

    Without a store it is known in this process only. Give it a store of its own,
    where the agent's tools can't write: whatever resets the store releases every
    stop. Both commands are logged.
    """

    def __init__(self, store: CounterStore | None = None, name: str = "kill-switch") -> None:
        if store is not None and not isinstance(store, CounterStore):
            raise TypeError(f"store must be a CounterStore, not {type(store).__name__}")
        self._store = store or InMemoryCounterStore()
        self._name = name
        self._file = self._file_id()

    @property
    def store(self) -> CounterStore:
        return self._store

    def stop(
        self, reason: str, by: str, *, agent: str | None = None, tenant: str | None = None
    ) -> Stop:
        """Stop an agent, a tenant, or without either of them everything.

        Returns the stop that is in force: the earlier one, if there was one.
        """
        target = self._one(agent, tenant) or _EVERYTHING
        now = float(round(time.time() * 1000))  # whole, so that every store keeps it exactly
        # Refused if there is a value already. The stop comes first and the text after it.
        if self._store.add(self._key(target), now, limit=now) is not None:
            text = json.dumps([str(by)[:100], str(reason)[:500]], ensure_ascii=False)
            data = text.encode("utf-8", "replace")
            for i in range(0, len(data), 6):  # a counter holds six bytes exactly
                value = float(int.from_bytes(data[i : i + 6].ljust(6), "big"))
                self._store.add(self._key(target, int(now), i // 6), value)
            _log.warning("%s %r stopped by %r: %r", *target, str(by), str(reason))
        return self._read(target) or self.stop(reason, by, agent=agent, tenant=tenant)

    def release(
        self,
        by: str,
        *,
        agent: str | None = None,
        tenant: str | None = None,
        everything: bool = False,
    ) -> bool:
        """End one stop. False if there was none.

        ``everything=True`` ends the stop of everything, not those of single
        agents and tenants.
        """
        target = self._one(agent, tenant)
        if (target is None) is not everything:
            raise ValueError("say what to release: agent=, tenant= or everything=True")
        target = target or _EVERYTHING
        at = self._store.get(self._key(target))
        if not at:
            return False
        self._store.reset(self._key(target))
        for i in range(_MAX_PARTS):
            key = self._key(target, int(at), i)
            if not self._store.get(key):
                break
            self._store.reset(key)
        _log.warning("%s %r released by %r", *target, str(by))
        return True

    def stopped(self, agent: str | None = None, tenant: str | None = None) -> Stop | None:
        """The stop that applies to this agent and tenant, or None."""
        return self._find([agent], tenant)

    def _find(self, agents: Iterable[Any], tenant: Any) -> Stop | None:
        if self._file_id() != self._file:
            raise RuntimeError("the file of the store was replaced")
        named = [("agent", agent) for agent in agents] + [("tenant", tenant)]
        targets = [_target(kind, name) for kind, name in named if name not in (None, "")]
        found = (self._read(target) for target in dict.fromkeys([_EVERYTHING, *targets]))
        return next((stop for stop in found if stop), None)

    def _read(self, target: _Target) -> Stop | None:
        at = self._store.get(self._key(target))
        if not at:
            return None
        data = b""
        for i in range(_MAX_PARTS):
            value = self._store.get(self._key(target, int(at), i))
            if not value:
                break
            data += int(value).to_bytes(6, "big")
        try:
            by, reason = json.loads(data)
        except ValueError:  # not written yet, or not completely
            by = reason = "unknown"
        kind, name = target
        shown = f"{kind} {name!r}" if name else kind
        return Stop(shown, reason, by, datetime.fromtimestamp(at / 1000, timezone.utc))

    @staticmethod
    def _one(agent: Any, tenant: Any) -> _Target | None:
        if agent is not None and tenant is not None:
            raise ValueError("name an agent or a tenant, not both")
        if agent is not None:
            return _target("agent", agent)
        return _target("tenant", tenant) if tenant is not None else None

    def _key(self, target: _Target, *part: int) -> str:
        return json.dumps([self._name, *target, *part])

    def _file_id(self) -> tuple[int, int] | None:
        """Which file the store has open: a stop in a new one would not be seen."""
        if not isinstance(self._store, SqliteCounterStore) or self._store.path == ":memory:":
            return None
        found = os.stat(self._store.path)
        return found.st_dev, found.st_ino


class KillSwitchEnforcer(Enforcer):
    """Block whatever a :class:`KillSwitch` has stopped, and everything if it can't be read.

    ``agent`` is the name an operator uses to stop this pipeline. Where several
    agents share it, put the name of each in ``ctx.metadata["agent_id"]`` as
    well; a stop of either applies. Tenants are matched with ``ctx.tenant_id``: a
    request without one isn't part of a stopped tenant.

    :meth:`protect` attaches it everywhere. If you attach it yourself, don't
    forget a boundary, and add it to the stream boundary only if the policy has
    other rules there: with rules of its own, a stream isn't checked with the
    rules for output any more.
    """

    def __init__(self, switch: KillSwitch, agent: str, name: str = "kill-switch") -> None:
        if not isinstance(switch, KillSwitch):
            raise TypeError(f"switch must be a KillSwitch, not {type(switch).__name__}")
        _target("agent", agent or "")
        self._switch = switch
        self._agent = agent
        self._name = name

    def protect(self, policy: Policy) -> Policy:
        """``policy`` with this check before everything else, at every boundary."""
        own = tuple(
            Rule(boundary, (), self, self._name)
            for boundary in Boundary
            # Without rules for streams, those for output apply, and this one with them.
            if boundary is not Boundary.STREAM or policy.for_boundary(boundary)
        )
        return Policy(own + policy.rules)

    @property
    def name(self) -> str:
        return self._name

    def decide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        try:
            stop = self._switch._find([self._agent, ctx.metadata.get(AGENT_ID_KEY)], ctx.tenant_id)
        except Exception as e:
            reason = f"stopped: the kill switch can't be read ({type(e).__name__})"
            return _refuse(payload, signals, reason, stopped="unknown")
        if stop is None:
            return _pass(payload, signals)
        reason = f"{stop.target} is stopped: {stop.reason}"
        at = stop.at.isoformat()
        return _refuse(payload, signals, reason, stopped=stop.target, by=stop.by, at=at)

    async def adecide(self, payload: Payload, signals: list[Signal], ctx: Context) -> Decision:
        if isinstance(self._switch.store, IN_MEMORY_STORES):
            return self.decide(payload, signals, ctx)
        import asyncio

        return await asyncio.to_thread(self.decide, payload, signals, ctx)


# ---------------------------------------------------------------------------
# In a policy file
# ---------------------------------------------------------------------------


def tool_rules_from_spec(*, tools: Mapping[str, Any], **options: Any) -> ToolRuleDetector:
    """``tool_rules`` in a policy file: ``tools`` maps names to the fields of a :class:`ToolRule`."""
    if not isinstance(tools, Mapping) or not all(isinstance(t, Mapping) for t in tools.values()):
        raise ValueError("tools must map tool names to their rules")
    return ToolRuleDetector([ToolRule(name, **spec) for name, spec in tools.items()], **options)


def kill_switch_from_spec(*, path: str, agent: str, **options: Any) -> KillSwitchEnforcer:
    """``kill_switch`` in a policy file: ``path`` is the SQLite file an operator writes to."""
    import sqlite3

    try:
        store = SqliteCounterStore(path)
    except sqlite3.Error as e:
        raise ValueError(f"can't open {path!r}: {e}") from e
    return KillSwitchEnforcer(KillSwitch(store), agent, **options)


__all__ = [
    "AGENT_ID_KEY",
    "AGENT_RUN_KEY",
    "AgentRun",
    "KillSwitch",
    "KillSwitchEnforcer",
    "StepLimit",
    "Stop",
    "ToolRule",
    "ToolRuleDetector",
    "kill_switch_from_spec",
    "pipeline_tool",
    "tool_rules_from_spec",
]
