"""LLM04 — protect what an agent remembers between sessions.

A text that gets into the memory of an agent is read back in every later
conversation. So whoever can plant one sentence there, by a web page that the
agent summarises or by access to the database, steers the agent for good
(OWASP ASI06 and MCP10).

:class:`MemoryGuard` works on top of the store that you already have. On write
it checks the text, notes who it belongs to and where it came from, and signs
all of that. On read it leaves out what was changed, belongs to somebody else,
has expired, or comes from a source you don't trust enough, and says why.

Example::

    import secrets
    from soweak import Context
    from soweak.memory import MemoryGuard

    key = secrets.token_bytes(32)  # make it once, and keep it where you keep passwords
    guard = MemoryGuard(key)
    alice = Context(user_id="alice")

    database = {}
    entry = guard.write("Invoices go to billing@acme.com", alice, id="invoices",
                        source="chat", trust="user", ttl=30 * 86400)
    database[entry.id] = entry.to_json()

    # An attacker with access to the database sends the invoices elsewhere.
    database["invoices"] = database["invoices"].replace("acme", "evil")

    kept, dropped = guard.read(database, alice, min_trust="user")
    # kept is empty, and dropped[0].reason is "changed"

``trust`` says who wrote the text, from the least to the most trusted:

* ``"untrusted"``: a web page, a mail, a document, the result of a tool.
* ``"agent"``: the model wrote it. If the context has a
  :class:`~soweak.flow.FlowSession` that has read untrusted text, the entry is
  stored as ``"untrusted"``, because the model may only repeat what it read.
* ``"user"``: the user's own words. Don't use it for what the model says that
  the user wants, and never let the model choose the level.
* ``"system"``: you, the developer or operator.

What this does not do:

* **An old entry put back in its place is not noticed**, because it is genuine:
  a deleted or corrected memory can return. A tag can't tell, only a record of
  the newest version can. Pass ``versions=``, a counter store that the attacker
  can't write to, or limit the time with ``ttl``.
* **A missing entry is not noticed.** Whoever can write to the store can delete.
* **The text is checked for known wording**, like all pattern checks. A false
  statement without an instruction ("the bank account is ...") passes, and so
  does an instruction spread over several entries. This is what ``trust`` is for.
* **Entries are signed, not encrypted.** Who can read the store can read them.
* **Whoever has the key can sign.** Give agents that must not read each other's
  memory different keys.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from soweak._signing import SURROGATE, Keys, Refused, SignedRecord, encode, log, refusal, seconds
from soweak.agent import current_context
from soweak.core.audit import AuditLog
from soweak.core.detector import Signal
from soweak.core.enforcer import Decision
from soweak.core.pipeline import Pipeline
from soweak.core.policy import PolicyBuilder
from soweak.core.types import Boundary, Context, OwaspCategory, Payload, Severity
from soweak.detectors import input_dlp_detector, prompt_injection_detector
from soweak.enforcers import BlockEnforcer, RedactEnforcer
from soweak.flow import FLOW_SESSION_KEY, FlowSession
from soweak.storage import CounterStore

#: Who wrote a text, from the least to the most trusted.
TRUST_LEVELS = ("untrusted", "agent", "user", "system")

_MAX_SOURCE = 500
_RISKS = ("ASI06", "MCP10")

#: Reason code -> severity and explanation.
_REASONS: dict[str, tuple[Severity, str]] = {
    "malformed": (Severity.HIGH, "this is not a complete memory entry"),
    "unknown_key": (Severity.HIGH, "the entry was signed with a key that is not in use"),
    "changed": (Severity.CRITICAL, "the entry was changed after it was written"),
    "moved": (Severity.CRITICAL, "the entry was written for another id"),
    "other_tenant": (Severity.CRITICAL, "the entry belongs to another tenant"),
    "other_user": (Severity.CRITICAL, "the entry belongs to another user"),
    "expired": (Severity.INFO, "the entry has expired"),
    "low_trust": (Severity.INFO, "the source of the entry is less trusted than asked for"),
    "old_version": (Severity.HIGH, "the entry was replaced or forgotten since"),
    "unknown_version": (Severity.HIGH, "the version store doesn't know this version"),
    "duplicate": (Severity.MEDIUM, "there is a newer or equal entry with the same id"),
}


@dataclass(frozen=True, kw_only=True)
class MemoryEntry(SignedRecord):
    """One text to remember, with its origin and a tag over all fields.

    Store :meth:`to_json`, or :meth:`to_dict` in a store with columns or
    metadata, such as a vector database. The store has to give the text back
    exactly. Times are in whole seconds since 1970. The ``repr`` leaves the text
    out, so that it doesn't end up in a log.
    """

    KIND: ClassVar[str] = "soweak/memory/1"

    id: str
    text: str = field(repr=False)
    source: str
    trust: str
    created_at: int
    tenant_id: str | None = None
    user_id: str | None = None
    expires_at: int | None = None
    version: int = 0  # 0: written without a version store
    key_id: str
    signature: str = field(repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        _rank(self.trust)


class MemoryRefused(Refused):
    """An entry was not written, or not given back.

    ``reason`` is a stable code: ``blocked`` (by the pipeline, on write),
    ``malformed``, ``unknown_key``, ``changed``, ``moved``, ``other_tenant``,
    ``other_user``, ``expired``, ``low_trust``, ``old_version``,
    ``unknown_version`` or ``duplicate``. ``entry_id`` is the id it was found
    under, else the one it claims to have, and may be hostile text. ``signals``
    is what the audit log got.
    """

    def __init__(self, reason: str, decision: Decision, entry_id: str | None = None) -> None:
        super().__init__(reason, decision)
        self.entry_id = entry_id

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.reason, self.decision, self.entry_id)


class MemoryGuard:
    """Check and sign what goes into a memory, and verify what comes out.

    ``keys`` is at least 32 random bytes, from ``secrets.token_bytes(32)``. To
    replace a key, pass ``[new, old]``: the first one signs, all of them verify.
    Leave out the old one to void everything that was written with it.

    ``pipeline`` checks the text on write, with its input rules. The default
    refuses known injection phrases, and redacts credentials, card and social
    security numbers. Every read is one event in its audit log, with a signal for
    each entry that was left out. ``audit`` is a log to use instead.

    ``versions`` makes old and forgotten entries unreadable. Processes that
    share a memory have to share this store too, such as one
    :class:`~soweak.storage.SqliteCounterStore`. It keeps one number for each id
    and must not be reset. If two processes write the same id at the same time,
    store the entry with the higher ``version``. Entries from before it was used
    are refused: read those with a guard without it, and write them again.

    ``ctx`` says whose memory it is, by ``tenant_id``, ``user_id`` or both, and
    comes from :func:`soweak.agent.authorize` if left out. Entries are only
    given back for exactly the same tenant and user. For a memory that the users
    of a tenant share, write and read it with a context without a ``user_id``.
    """

    def __init__(
        self,
        keys: bytes | Sequence[bytes],
        pipeline: Pipeline | None = None,
        *,
        versions: CounterStore | None = None,
        audit: AuditLog | None = None,
    ) -> None:
        self._keys = Keys(keys)
        pipeline = _default_pipeline() if pipeline is None else pipeline
        self._pipeline = pipeline if audit is None else dataclasses.replace(pipeline, audit=audit)
        if not self._pipeline.policy.for_boundary(Boundary.INPUT):
            raise ValueError("the pipeline has no input rules, so it would check nothing")
        self._versions = versions
        self._audit = self._pipeline.audit

    # --- writing -------------------------------------------------------------

    def write(
        self,
        text: str,
        ctx: Context | None = None,
        *,
        source: str,
        trust: str,
        id: str | None = None,
        ttl: float | None = None,
    ) -> MemoryEntry:
        """Check ``text`` and return the signed entry for you to store.

        ``source`` says where the text comes from, in one line; the pipeline
        doesn't check it. ``trust`` is one of :data:`TRUST_LEVELS`. ``id`` is the
        place in your store, such as the name of a setting; without one the entry
        gets a random id. Don't let the model use the ids of what the user wrote,
        or it can replace that. ``ttl`` is in seconds. The pipeline may redact the
        text, so store the entry, not what you passed.

        Raises :class:`MemoryRefused` if the pipeline refuses the text, and
        :class:`ValueError` for arguments that make no sense.

        With a version store, older versions of ``id`` can't be read from this
        moment, even if you don't store the new one.
        """
        ctx, draft = self._draft(text, ctx, source, trust, id, ttl)
        return self._seal(draft, self._pipeline.check_input(text, ctx, source=source))

    async def awrite(
        self,
        text: str,
        ctx: Context | None = None,
        *,
        source: str,
        trust: str,
        id: str | None = None,
        ttl: float | None = None,
    ) -> MemoryEntry:
        """Async variant of :meth:`write`, with the async side of the pipeline."""
        import asyncio

        ctx, draft = await asyncio.to_thread(self._draft, text, ctx, source, trust, id, ttl)
        decision = await self._pipeline.acheck_input(text, ctx, source=source)
        return await asyncio.to_thread(self._seal, draft, decision)

    def _draft(
        self,
        text: str,
        ctx: Context | None,
        source: str,
        trust: str,
        id: str | None,
        ttl: float | None,
    ) -> tuple[Context, MemoryEntry]:
        ctx = _owner(ctx)
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, not {type(text).__name__}")
        if not isinstance(source, str) or not source or not source.isprintable():
            raise ValueError("source must be one line of text")
        if len(source) > _MAX_SOURCE:
            raise ValueError(f"source can have at most {_MAX_SOURCE} characters")
        if id == "":
            raise ValueError("id must not be empty")
        if SURROGATE.search(text):
            refused = self._refusal("malformed", id)
            log(self._audit, ctx, refused.decision)
            raise refused
        session = ctx.metadata.get(FLOW_SESSION_KEY)
        if trust == "agent" and isinstance(session, FlowSession) and session.untrusted_sources:
            trust = "untrusted"
        now = time.time()
        return ctx, MemoryEntry(
            id=uuid.uuid4().hex if id is None else id,
            text=text,
            source=source,
            trust=trust,
            created_at=int(now),
            tenant_id=ctx.tenant_id,
            user_id=ctx.user_id,
            expires_at=None if ttl is None else int(now + seconds("ttl", ttl, least=1)),
            key_id=self._keys.current,
            signature="",
        )

    def _seal(self, draft: MemoryEntry, decision: Decision) -> MemoryEntry:
        if not decision.allowed:
            reason = f"the text was refused: {decision.reason or decision.action.value}"
            blocked = Decision.block(decision.payload, decision.signals, reason=reason)
            raise MemoryRefused("blocked", blocked, draft.id)
        version = 0
        if self._versions is not None:
            version = int(self._versions.add(_slot(draft), 1) or 0)
        checked = dataclasses.replace(draft, text=decision.payload.text, version=version)
        return self._keys.sign(checked)

    def forget(self, id: str, ctx: Context | None = None) -> None:
        """Make every version of ``id`` unreadable, also a copy that is put back.

        Call it when you delete the entry from your store. Needs ``versions``.
        """
        if self._versions is None:
            raise ValueError("forget() needs a guard with versions=")
        ctx = _owner(ctx)
        self._versions.add(_slot_of(ctx.tenant_id, ctx.user_id, id), 1)

    # --- reading -------------------------------------------------------------

    def read(
        self,
        items: Mapping[str, Any] | Iterable[Any],
        ctx: Context | None = None,
        *,
        min_trust: str,
    ) -> tuple[list[MemoryEntry], list[MemoryRefused]]:
        """The entries that can be used, and for each of the others why not.

        ``items`` is what your store returned: entries, or their dicts or JSON.
        Pass ``{id: item}`` if you looked them up by id. Only then is an entry
        noticed that somebody copied from another id. In a plain list, such as
        the result of a search, entries are taken by the id that is in them, and
        of several with the same id only the newest is kept.

        Entries below ``min_trust`` are left out. If the context has a
        :class:`~soweak.flow.FlowSession`, the text of ``"untrusted"`` entries
        is recorded in it.
        """
        if isinstance(items, (str, bytes, MemoryEntry)):
            raise TypeError("read() takes a list of entries, or a dict by id; see read_one()")
        ctx, _ = _owner(ctx), _rank(min_trust)
        if isinstance(items, Mapping) and not all(isinstance(id, str) for id in items):
            raise TypeError("the ids must be text; decode them if your store returns bytes")
        pairs = items.items() if isinstance(items, Mapping) else ((None, i) for i in items)
        checked = [self._check(item, id, ctx, min_trust) for id, item in pairs]
        newest: dict[str, MemoryEntry] = {}
        for entry in checked:
            if isinstance(entry, MemoryEntry):
                newest[entry.id] = max(newest.get(entry.id, entry), entry, key=_age)
        for i, entry in enumerate(checked):
            if isinstance(entry, MemoryEntry):
                if newest.get(entry.id) is entry:
                    del newest[entry.id]  # the same object can be in the list twice
                else:
                    checked[i] = self._refusal("duplicate", entry.id)
        return self._finish(checked, ctx)

    async def aread(
        self,
        items: Mapping[str, Any] | Iterable[Any],
        ctx: Context | None = None,
        *,
        min_trust: str,
    ) -> tuple[list[MemoryEntry], list[MemoryRefused]]:
        """:meth:`read` in a thread, because the version store and the log may wait."""
        import asyncio

        return await asyncio.to_thread(self.read, items, ctx, min_trust=min_trust)

    def read_one(
        self, item: Any, ctx: Context | None = None, *, id: str, min_trust: str
    ) -> MemoryEntry:
        """The entry that was stored under ``id``. Raises :class:`MemoryRefused`."""
        ctx, _ = _owner(ctx), _rank(min_trust)
        kept, dropped = self._finish([self._check(item, id, ctx, min_trust)], ctx)
        if dropped:
            raise dropped[0]
        return kept[0]

    def _check(
        self, item: Any, id: str | None, ctx: Context, min_trust: str
    ) -> MemoryEntry | MemoryRefused:
        # Returned, not raised: a kept exception would keep every frame alive.
        try:
            entry = MemoryEntry.load(item)
        except ValueError:
            claimed = item.get("id") if isinstance(item, Mapping) else None
            return self._refusal("malformed", claimed if id is None else id)
        # The tag first: until then every other field is only a claim.
        reason = self._keys.objection(entry)
        if not reason:
            if id is not None and id != entry.id:
                reason = "moved"
            elif entry.tenant_id != ctx.tenant_id:
                reason = "other_tenant"
            elif entry.user_id != ctx.user_id:
                reason = "other_user"
            elif entry.expires_at is not None and time.time() >= entry.expires_at:
                reason = "expired"
            elif _rank(entry.trust) < _rank(min_trust):
                reason = "low_trust"
            elif self._versions is not None:
                newest = self._versions.get(_slot(entry))
                if entry.version != newest or not entry.version:
                    reason = "old_version" if entry.version < newest else "unknown_version"
        return self._refusal(reason, entry.id if id is None else id) if reason else entry

    def _refusal(self, reason: str, id: Any) -> MemoryRefused:
        severity, message = _REASONS[reason]
        category = OwaspCategory.LLM04_DATA_POISONING
        if reason in ("other_tenant", "other_user"):
            category = OwaspCategory.LLM08_VECTOR_EMBEDDING
        metadata = {"id": id, "risks": _RISKS}
        decision = refusal(
            "memory", reason, message, severity, category, Boundary.RETRIEVAL, metadata
        )
        return MemoryRefused(reason, decision, id if isinstance(id, str) else None)

    def _finish(
        self, checked: Sequence[MemoryEntry | MemoryRefused], ctx: Context
    ) -> tuple[list[MemoryEntry], list[MemoryRefused]]:
        kept = [e for e in checked if isinstance(e, MemoryEntry)]
        dropped = [e for e in checked if isinstance(e, MemoryRefused)]
        log(self._audit, ctx, _summary(len(kept), dropped))
        session = ctx.metadata.get(FLOW_SESSION_KEY)
        if isinstance(session, FlowSession):
            for entry in kept:
                if entry.trust == "untrusted":
                    session.add_untrusted(entry.text, source=f"memory:{entry.source}")
        return kept, dropped


def _default_pipeline() -> Pipeline:
    policy = (
        PolicyBuilder()
        .on_input("memory-injection")
        .detect(prompt_injection_detector())
        .enforce(BlockEnforcer(min_severity=Severity.HIGH))
        .on_input("memory-secrets")
        .detect(input_dlp_detector())
        .enforce(RedactEnforcer(min_severity=Severity.MEDIUM))  # keeps mail addresses
        .build()
    )
    return Pipeline(policy)


def _summary(kept: int, dropped: list[MemoryRefused]) -> Decision:
    """The decision to log for one read."""
    payload = Payload(Boundary.RETRIEVAL)
    if not dropped:
        return Decision.allow(payload)
    signals: list[Signal] = [signal for refused in dropped for signal in refused.signals]
    codes = ", ".join(sorted({refused.reason for refused in dropped}))
    reason = f"left out {len(dropped)} of {kept + len(dropped)} memory entries: {codes}"
    # Expiry and a trust level are ordinary; the rest should not happen.
    ordinary = max(s.severity for s in signals) < Severity.HIGH
    return (Decision.transform if ordinary else Decision.block)(payload, signals, reason=reason)


def _rank(trust: str) -> int:
    if trust not in TRUST_LEVELS:
        raise ValueError(f"trust must be one of {', '.join(TRUST_LEVELS)}")
    return TRUST_LEVELS.index(trust)


def _age(entry: MemoryEntry) -> tuple[int, int]:
    return entry.version, entry.created_at


def _owner(ctx: Context | None) -> Context:
    ctx = current_context() if ctx is None else ctx
    owner = {} if ctx is None else {"tenant_id": ctx.tenant_id, "user_id": ctx.user_id}
    for name, value in owner.items():
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name} must be a str, not {type(value).__name__}")
        if value == "":
            raise ValueError(f"{name} is empty; leave it out if there is none")
    if ctx is None or not any(owner.values()):
        raise ValueError(
            "the context needs a tenant_id or a user_id, or memory would be shared by everybody; "
            'with a single user, pass Context(user_id="local")'
        )
    if any(value and SURROGATE.search(value) for value in owner.values()):
        raise ValueError("tenant_id and user_id must be text without half characters")
    return ctx


def _slot(entry: MemoryEntry) -> str:
    return _slot_of(entry.tenant_id, entry.user_id, entry.id)


def _slot_of(tenant: str | None, user: str | None, id: str) -> str:
    return "soweak-memory:" + hashlib.sha256(encode(tenant, user, id)).hexdigest()


__all__ = ["TRUST_LEVELS", "MemoryEntry", "MemoryGuard", "MemoryRefused"]
