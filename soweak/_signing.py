"""Shared by :mod:`soweak.memory` and :mod:`soweak.messages`: records with an HMAC.

The tag covers a name for the kind of record and every field, each with its type
and length: ``s5:hello`` for text (UTF-8), ``i2:42`` for a number, ``n0:`` for
nothing. So two different records never have the same signed bytes, and a tag
made for a memory entry is never valid for a message, also under the same key.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, TypeVar

from soweak.adapters.errors import SecurityError
from soweak.core.audit import AuditEvent, AuditLog
from soweak.core.detector import Signal
from soweak.core.enforcer import Decision
from soweak.core.types import Boundary, Context, OwaspCategory, Payload, Severity

_MIN_KEY = 32
_MAX_INT = 2**63
_MAX_SECONDS = 10**10
#: Half of a character. UTF-8, and so most stores, can't hold one.
SURROGATE = re.compile("[\ud800-\udfff]")

R = TypeVar("R", bound="SignedRecord")


def seconds(name: str, value: Any, least: float = 0) -> float:
    """A length of time that is one: not NaN, not infinite, and not ``True``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number of seconds")
    if not least <= value <= _MAX_SECONDS:  # NaN is in no range
        raise ValueError(f"{name} must be between {least} and {_MAX_SECONDS} seconds")
    return float(value)


def encode(*values: str | int | None) -> bytes:
    """Bytes that only these values, in this order, have."""
    parts = []
    for value in values:
        if value is None:
            kind, data = b"n", b""
        elif isinstance(value, str):
            kind, data = b"s", value.encode("utf-8")
        else:
            kind, data = b"i", b"%d" % value
        parts.append(b"%s%d:%s" % (kind, len(data), data))
    return b"".join(parts)


class SignedRecord:
    """Base of the frozen dataclasses. Fields are text, whole numbers or ``None``.

    Types are checked on creation: ``True`` isn't 1, and NaN isn't a time.
    """

    KIND: ClassVar[str]

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):  # type: ignore[arg-type]
            value = getattr(self, field.name)
            kind, _, optional = str(field.type).partition(" | ")
            if value is None and optional:
                continue
            if kind == "str":
                if not isinstance(value, str) or SURROGATE.search(value):
                    raise ValueError(f"{field.name} must be text without half characters")
            elif not isinstance(value, int) or isinstance(value, bool) or abs(value) >= _MAX_INT:
                raise ValueError(f"{field.name} must be a whole number")

    def to_dict(self) -> dict[str, str | int]:
        """The fields that have a value, for a store with columns or metadata."""
        fields = dataclasses.fields(self)  # type: ignore[arg-type]
        return {f.name: v for f in fields if (v := getattr(self, f.name)) is not None}

    def to_json(self) -> str:
        """One string, for any store or transport."""
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls: type[R], data: Mapping[str, Any]) -> R:
        """Read what :meth:`to_dict` gave. Other keys are ignored: they aren't signed.

        Raises :class:`ValueError` if a field is missing or has a wrong type.
        This doesn't check the tag.
        """
        if not isinstance(data, Mapping):
            raise ValueError(f"a {cls.__name__} is read from a dict")
        names = [f.name for f in dataclasses.fields(cls)]  # type: ignore[arg-type]
        try:
            return cls(**{name: data[name] for name in names if name in data})
        except TypeError:
            raise ValueError(f"a field of the {cls.__name__} is missing") from None

    @classmethod
    def from_json(cls: type[R], text: str | bytes) -> R:
        """Read what :meth:`to_json` gave. Like :meth:`from_dict`, doesn't check the tag."""
        try:
            data = json.loads(text)
        except (TypeError, ValueError, RecursionError):
            raise ValueError(f"this is not the JSON of a {cls.__name__}") from None
        return cls.from_dict(data)

    @classmethod
    def load(cls: type[R], item: Any) -> R:
        """``item`` as a record, from any of its forms."""
        if isinstance(item, cls):
            return item
        return cls.from_json(item) if isinstance(item, (str, bytes)) else cls.from_dict(item)


class Keys:
    """Signs with the first key and verifies with all of them. Never shows a key."""

    def __init__(self, keys: bytes | Sequence[bytes]) -> None:
        listed: list[Any] = list(keys) if isinstance(keys, (list, tuple)) else [keys]
        if not listed:
            raise ValueError("there is no key")
        for key in listed:
            if not isinstance(key, bytes):
                raise TypeError(f"a key must be bytes, not {type(key).__name__}")
            if len(key) < _MIN_KEY:
                raise ValueError(f"a key needs at least {_MIN_KEY} bytes, not {len(key)}")
            if len(set(key)) < 8:
                raise ValueError("this key isn't random; use secrets.token_bytes(32)")
        # An id made from the key can't be given to a second key by mistake.
        self._by_id: dict[str, bytes] = {_tag(key, "soweak/key-id/1")[:16]: key for key in listed}
        self.current = next(iter(self._by_id))

    @property
    def ids(self) -> frozenset[str]:
        return frozenset(self._by_id)

    def sign(self, record: R) -> R:
        """``record``, made with ``key_id=keys.current``, with its tag."""
        fields: dict[str, Any] = {"signature": _signature(self._by_id[self.current], record)}
        return dataclasses.replace(record, **fields)  # type: ignore[type-var]

    def objection(self, record: Any) -> str:
        """``"unknown_key"``, ``"changed"``, or ``""`` for a record signed with one of the keys."""
        key = self._by_id.get(record.key_id)
        if key is None:
            return "unknown_key"
        expected = _signature(key, record).encode()
        return "" if hmac.compare_digest(expected, record.signature.encode()) else "changed"


def _tag(key: bytes, *values: str | int | None) -> str:
    return hmac.new(key, encode(*values), hashlib.sha256).hexdigest()


def _signature(key: bytes, record: Any) -> str:
    names = [f.name for f in dataclasses.fields(record) if f.name != "signature"]
    return _tag(key, record.KIND, *(getattr(record, name) for name in names))


class Refused(SecurityError):
    """``reason`` is a stable code; the text of the exception explains it."""

    def __init__(self, reason: str, decision: Decision) -> None:
        super().__init__(decision)
        self.reason = reason

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.reason, self.decision)


def refusal(
    detector: str,
    rule: str,
    message: str,
    severity: Severity,
    category: OwaspCategory,
    boundary: Boundary,
    metadata: dict[str, Any],
) -> Decision:
    """A BLOCK with one signal. ``message`` is ours: never text from the record."""
    shown = {k: _shown(v) for k, v in metadata.items()}
    signal = Signal(detector, category, severity, message=message, metadata={"rule": rule, **shown})
    return Decision.block(Payload(boundary), [signal], reason=message)


def _shown(value: Any) -> Any:
    """Text that somebody else chose, short and fit for any log."""
    if not isinstance(value, str):
        return value if isinstance(value, tuple) else None
    return value[:200].encode("utf-8", "backslashreplace").decode()


def log(audit: AuditLog | None, ctx: Context, decision: Decision) -> None:
    if audit is not None:
        audit.record(
            AuditEvent(
                request_id=ctx.request_id,
                boundary=decision.payload.boundary,
                signals=list(decision.signals),
                decision=decision,
                user_id=ctx.user_id,
                tenant_id=ctx.tenant_id,
                session_id=ctx.session_id,
            )
        )
