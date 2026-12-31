"""LLM06 — messages between agents that can't be forged, changed or replayed.

An agent that acts on what another agent writes has to know who really wrote it
(OWASP ASI07, ASI03 and MCP07). :class:`MessageSigner` signs a message for one
recipient, and :class:`MessageVerifier` accepts it once, for a short time.

Example::

    import secrets
    from soweak.messages import MessageRefused, MessageSigner, MessageVerifier
    from soweak.storage import InMemoryWindowStore

    key = secrets.token_bytes(32)  # known to the planner and to billing, nobody else
    planner = MessageSigner("planner", key)
    billing = MessageVerifier({"planner": key}, recipient="billing", store=InMemoryWindowStore())

    wire = planner.sign("refund order 17: 5 EUR", recipient="billing").to_json()
    refused = []

    try:  # somebody in the queue wants more
        billing.verify(wire.replace("5 EUR", "5000 EUR"))
    except MessageRefused as error:
        refused.append(error.reason)  # "changed"

    order = billing.verify(wire).body  # the real one

    try:  # and the same refund a second time
        billing.verify(wire)
    except MessageRefused as error:
        refused.append(error.reason)  # "replayed"

**Use one key for each pair of agents.** The tag is an HMAC, so everybody who can
verify a message can also sign one. If the planner used one key with billing and
with a search agent, the search agent could write to billing as the planner. Make
a key for planner and billing and another one for planner and search, and give
each agent only its own. If you can't have shared secrets between agents, you
need public-key signatures, which the standard library doesn't have.

What this does not do:

* **It proves who sent a message, not that the message is harmless.** An agent
  that was itself misled signs what it was told to. Check ``body`` like any
  other text from outside, for example with ``pipeline.check_retrieval([body])``,
  and check what the sender is allowed to ask for.
* **Messages are signed, not encrypted.** Whoever carries them can read them.
* **A message that is held back or lost is not noticed**, and neither is a
  changed order. Number them in ``body`` if that matters.
* **Replays are found in** ``store`` **only.** Processes that act for the same
  recipient have to share one. After a restart, an in-memory store accepts
  messages again that are younger than ``max_age``.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from soweak._signing import SURROGATE, Keys, Refused, SignedRecord, encode, log, refusal, seconds
from soweak.agent import current_context
from soweak.core.audit import AuditLog
from soweak.core.enforcer import Decision
from soweak.core.types import Boundary, Context, OwaspCategory, Payload, Severity
from soweak.storage import WindowStore

_RISKS = ("ASI07", "ASI03", "MCP07")

#: Reason code -> severity and explanation.
_REASONS: dict[str, tuple[Severity, str]] = {
    "malformed": (Severity.HIGH, "this is not a complete message"),
    "unknown_sender": (Severity.HIGH, "there is no key for this sender"),
    "unknown_key": (Severity.HIGH, "the message was signed with a key the sender doesn't use"),
    "changed": (Severity.CRITICAL, "the message was changed, or signed by somebody else"),
    "wrong_recipient": (Severity.HIGH, "the message is for another recipient"),
    "wrong_conversation": (Severity.HIGH, "the message belongs to another conversation"),
    "too_old": (Severity.MEDIUM, "the message is too old"),
    "from_future": (Severity.MEDIUM, "the message has a time in the future"),
    "replayed": (Severity.CRITICAL, "the message was received before"),
}


@dataclass(frozen=True, kw_only=True)
class SignedMessage(SignedRecord):
    """A message with a tag over all fields. Send :meth:`to_json` or :meth:`to_dict`.

    ``sent_at`` is in whole seconds since 1970. The ``repr`` leaves the body out,
    so that it doesn't end up in a log.
    """

    KIND: ClassVar[str] = "soweak/message/1"

    sender: str
    recipient: str
    body: str = field(repr=False)
    id: str
    sent_at: int
    conversation_id: str | None = None
    key_id: str
    signature: str = field(repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.sender or not self.recipient:
            raise ValueError("sender and recipient must not be empty")


class MessageRefused(Refused):
    """A message must not be acted on.

    ``reason`` is a stable code: ``malformed``, ``unknown_sender``,
    ``unknown_key``, ``changed``, ``wrong_recipient``, ``wrong_conversation``,
    ``too_old``, ``from_future`` or ``replayed``. ``signals[0].metadata`` has the
    ``sender`` and ``id`` that the message claims to have.
    """


class MessageSigner:
    """Signs the messages of one agent.

    ``key`` is at least 32 random bytes, from ``secrets.token_bytes(32)``, that
    only this agent and the recipient have: use one signer for each recipient.
    """

    def __init__(self, sender: str, key: bytes) -> None:
        self._sender = _name("sender", sender)
        self._keys = Keys(key)

    def sign(
        self, body: str, *, recipient: str, conversation_id: str | None = None
    ) -> SignedMessage:
        """A signed message with a new id and the current time.

        ``body`` is text; for structured content use ``json.dumps``. To send it
        again after an error, sign it again, or the recipient sees a replay.
        """
        return self._keys.sign(
            SignedMessage(
                sender=self._sender,
                recipient=recipient,
                body=body,
                id=uuid.uuid4().hex,
                sent_at=int(time.time()),
                conversation_id=conversation_id,
                key_id=self._keys.current,
                signature="",
            )
        )


class MessageVerifier:
    """Accepts messages for one recipient, each of them once.

    ``keys_by_sender`` has the key of every agent that may write to this one. To
    replace a key, give ``[new, old]`` until the sender uses the new one.

    ``store`` remembers the ids of accepted messages for as long as they are
    valid: an :class:`~soweak.storage.InMemoryWindowStore` for one process, a
    :class:`~soweak.storage.SqliteWindowStore` for several on one machine. Those
    need the same ``max_age`` and ``max_skew``. Don't share it with rate limits.

    A message is valid for ``max_age`` seconds after it was sent. Clocks may
    differ by ``max_skew`` seconds.
    """

    def __init__(
        self,
        keys_by_sender: Mapping[str, bytes | Sequence[bytes]],
        *,
        recipient: str,
        store: WindowStore,
        max_age: float = 300,
        max_skew: float = 30,
        audit: AuditLog | None = None,
    ) -> None:
        if not keys_by_sender:
            raise ValueError("there is no sender")
        self._keys = {_name("sender", s): Keys(keys) for s, keys in keys_by_sender.items()}
        ids = [id for keys in self._keys.values() for id in keys.ids]
        if len(ids) != len(set(ids)):
            raise ValueError("two senders have the same key, so each could sign as the other")
        if not isinstance(store, WindowStore):
            raise TypeError("store must be a WindowStore, such as InMemoryWindowStore()")
        self._recipient = _name("recipient", recipient)
        self._store = store
        self._max_age = seconds("max_age", max_age)
        self._max_skew = seconds("max_skew", max_skew)
        # From the earliest moment a message is valid to after the last one, also
        # when a process whose clock is ahead cleans up. Without the last second
        # the id would be gone at the very moment the message is max_age old.
        self._remember = self._max_age + 2 * self._max_skew + 1
        self._audit = audit

    def verify(
        self,
        message: SignedMessage | Mapping[str, Any] | str | bytes,
        *,
        conversation_id: str | None = None,
    ) -> SignedMessage:
        """The message, if it can be acted on. Raises :class:`MessageRefused`.

        Pass ``conversation_id`` if you wait for a message in one conversation;
        without it, look at the one in the message. A message counts as received
        once this returns, also if handling it fails afterwards.
        """
        ctx = current_context() or Context()
        try:
            received = SignedMessage.load(message)
        except ValueError:
            claimed = message if isinstance(message, Mapping) else {}
            raise self._refusal("malformed", claimed, ctx) from None
        shown = {"sender": received.sender, "id": received.id}
        if reason := self._objection(received, conversation_id):
            raise self._refusal(reason, shown, ctx)
        accepted = Decision.allow(Payload(Boundary.INPUT))
        accepted.metadata.update(shown)
        log(self._audit, ctx, accepted)
        return received

    async def averify(
        self,
        message: SignedMessage | Mapping[str, Any] | str | bytes,
        *,
        conversation_id: str | None = None,
    ) -> SignedMessage:
        """:meth:`verify` in a thread, because the store and the log may wait."""
        import asyncio

        return await asyncio.to_thread(self.verify, message, conversation_id=conversation_id)

    def _objection(self, message: SignedMessage, conversation_id: str | None) -> str:
        keys = self._keys.get(message.sender)
        if keys is None:
            return "unknown_sender"
        # The tag first: until then every other field is only a claim.
        if reason := keys.objection(message):
            return reason
        if message.recipient != self._recipient:
            return "wrong_recipient"
        if conversation_id is not None and message.conversation_id != conversation_id:
            return "wrong_conversation"
        age = time.time() - message.sent_at
        if age > self._max_age:
            return "too_old"
        if age < -self._max_skew:
            return "from_future"
        # Last, so that nobody can use up the id of a message or fill the store.
        return "" if self._is_new(message) else "replayed"

    def _is_new(self, message: SignedMessage) -> bool:
        key = hashlib.sha256(encode(message.recipient, message.sender, message.id)).hexdigest()
        # The time in the message, not of this clock: all copies of a message are
        # then one event at one moment, whichever process records it.
        event = f"soweak-message:{key}", float(message.sent_at), self._remember
        # Looking first keeps replays out of the store. Recording decides.
        return self._store.count(*event) == 0 and self._store.record(*event) == 1

    def _refusal(self, reason: str, claimed: Mapping[str, Any], ctx: Context) -> MessageRefused:
        severity, message = _REASONS[reason]
        metadata = {"sender": claimed.get("sender"), "id": claimed.get("id"), "risks": _RISKS}
        category = OwaspCategory.LLM06_EXCESSIVE_AGENCY
        decision = refusal(
            "messages", reason, message, severity, category, Boundary.INPUT, metadata
        )
        log(self._audit, ctx, decision)
        return MessageRefused(reason, decision)


def _name(what: str, value: Any) -> str:
    if not isinstance(value, str) or not value or SURROGATE.search(value):
        raise ValueError(f"{what} must be text, and not empty")
    return value


__all__ = ["MessageRefused", "MessageSigner", "MessageVerifier", "SignedMessage"]
