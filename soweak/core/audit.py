"""Audit log: AuditEvent + sinks (in-memory, JSON-lines file).

Every :class:`AuditLog` implementation exposes synchronous
:meth:`AuditLog.record` and async :meth:`AuditLog.arecord`. The async
default delegates to the sync impl, so existing sync sinks work in async
pipelines without changes. Override ``arecord`` when you want non-blocking
I/O (network sinks, async DB clients, etc.).

Sinks that hold OS resources implement context-manager protocol; call
:meth:`AuditLog.close` (or use ``with`` syntax) to release them.
"""

from __future__ import annotations

import contextlib
import json
import threading
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import IO, Any

from soweak.core.content import iter_strings, map_strings
from soweak.core.detector import Signal
from soweak.core.enforcer import Decision
from soweak.core.types import Boundary


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class AuditEvent:
    """A single audit record covering one pipeline invocation at one boundary."""

    request_id: str
    boundary: Boundary
    signals: list[Signal]
    decision: Decision
    timestamp: datetime = field(default_factory=_utcnow)
    user_id: str | None = None
    tenant_id: str | None = None
    session_id: str | None = None

    def to_dict(self, record_matched_text: bool = True) -> dict[str, Any]:
        """Return a JSON-ready dict.

        With ``record_matched_text=False`` the matched text is replaced by its
        length and scrubbed from messages and metadata, so the audit trail
        doesn't become a second copy of the secrets it reports.
        """
        return {
            "timestamp": self.timestamp.isoformat(),
            "request_id": self.request_id,
            "user_id": self.user_id,
            "tenant_id": self.tenant_id,
            "session_id": self.session_id,
            "boundary": self.boundary.value,
            "signals": [_signal_to_dict(s, record_matched_text) for s in self.signals],
            "decision": {
                "action": self.decision.action.value,
                "reason": self.decision.reason,
                "metadata": self.decision.metadata,
            },
        }

    def to_json(self, record_matched_text: bool = True) -> str:
        return json.dumps(self.to_dict(record_matched_text), default=str, ensure_ascii=False)


def _signal_to_dict(s: Signal, record_matched_text: bool = True) -> dict[str, Any]:
    d = asdict(s)
    d["category"] = s.category.value
    d["severity"] = s.severity.label
    if record_matched_text or not s.matched_text:
        return d
    d["matched_text"] = None
    # Length only: a hash of a low-entropy value such as an SSN is reversible.
    d["matched_length"] = len(s.matched_text)
    # A detector may also have copied part of the match into its metadata.
    details = {k: v for k, v in d["metadata"].items() if k not in _LABELS}
    copies = {
        text
        for text in iter_strings(details)
        if len(text) >= 4 and (text in s.matched_text or s.matched_text in text)
    }
    # What an encoded match says looks nothing like the match itself.
    copies.update(iter_strings(details.get("decoded")))
    secrets = sorted({s.matched_text, *copies} - {""}, key=len, reverse=True)

    def withhold(text: str) -> str:
        for secret in secrets:
            text = text.replace(secret, "[withheld]")
        return text

    d["message"] = withhold(d["message"])
    d["metadata"].update(map_strings(details, withhold))
    return d


#: Metadata that names the rule, not the text it matched.
_LABELS = frozenset({"attack_type", "pattern"})


class AuditLog(ABC):
    """Sink that receives every pipeline decision.

    Synchronous backends implement :meth:`record`. Async-aware backends
    can override :meth:`arecord` to perform non-blocking writes; the
    default ``arecord`` runs ``record`` in a worker thread, keeping
    soweak's :meth:`~soweak.Pipeline.arun` from blocking the event loop on
    slow sinks.
    """

    @abstractmethod
    def record(self, event: AuditEvent) -> None: ...

    async def arecord(self, event: AuditEvent) -> None:
        """Async variant of :meth:`record`.

        Default implementation runs the sync :meth:`record` in the event
        loop's default executor, so blocking I/O in ``record`` doesn't
        stall the loop. Override for native-async sinks.
        """
        import asyncio

        await asyncio.get_running_loop().run_in_executor(None, self.record, event)

    def close(self) -> None:  # noqa: B027 - optional to override
        """Release any held resources. Default: no-op."""

    def __enter__(self) -> AuditLog:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class InMemoryAuditLog(AuditLog):
    """Keeps events in a list. Thread-safe. Useful for tests and local dev."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []
        self._lock = threading.Lock()

    def record(self, event: AuditEvent) -> None:
        with self._lock:
            self._events.append(event)

    @property
    def events(self) -> list[AuditEvent]:
        with self._lock:
            return list(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)


class JsonLinesAuditLog(AuditLog):
    """Append one JSON object per line to a file.

    Holds the file handle open for the lifetime of the log (rather than
    re-opening per record). Thread-safe. Always call :meth:`close` (or use
    as a context manager) to release the descriptor cleanly.

    Matched text is withheld by default because it is usually the very secret
    that was detected. Pass ``record_matched_text=True`` to keep it.
    """

    def __init__(self, path: str | Path, record_matched_text: bool = False) -> None:
        self.path = Path(path)
        self._record_text = record_matched_text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh: IO[str] | None = self.path.open("a", encoding="utf-8")

    def record(self, event: AuditEvent) -> None:
        line = event.to_json(record_matched_text=self._record_text)
        with self._lock:
            if self._fh is None:
                raise RuntimeError("JsonLinesAuditLog is closed")
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.flush()
                finally:
                    self._fh.close()
                    self._fh = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()
