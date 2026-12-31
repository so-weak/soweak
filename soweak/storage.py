"""Pluggable storage backends for budgets and rate limits.

Two abstract interfaces:

* :class:`CounterStore` — atomic counter operations for token / cost
  budgets. ``add(key, delta, limit=None)`` returns the new total, or
  ``None`` when the operation would exceed ``limit`` (no-op in that case).
* :class:`WindowStore` — sliding-window event store for rate limits.
  ``record(key, timestamp, window_seconds)`` adds an event and returns
  the count of events in the trailing window.

Built-in implementations:

* :class:`InMemoryCounterStore` / :class:`InMemoryWindowStore` — default
  in-process, thread-safe. State resets on restart.
* :class:`SqliteCounterStore` / :class:`SqliteWindowStore` — file-backed,
  survive restarts; safe for a single host. Connections are held open for
  the lifetime of the store, lock-serialised, and explicitly closed via
  :meth:`close` (or by using the store as a context manager). For
  multi-host deployments swap in a Redis backend by subclassing either
  ABC.

Pass a store to :class:`TokenBudget`, :class:`CostBudget`,
:class:`RateLimiter`, and :class:`RateLimitEnforcer` to share state
across replicas or persist across restarts.
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sqlite3

_log = logging.getLogger(__name__)

#: How long to keep retrying a database that is locked while it is opened.
_OPEN_TIMEOUT_SECONDS = 5.0

#: Expired entries removed per recorded event. Every event adds at most one
#: entry, so anything above 1 keeps up while bounding the work of one call.
_PRUNE_PER_RECORD = 8


def _open_sqlite(path: str) -> sqlite3.Connection:
    """Open ``path`` in WAL mode, in autocommit (callers use BEGIN/COMMIT).

    SQLite ignores the busy timeout while switching a file to WAL, so workers
    that start together get "database is locked" straight away. Retry that.
    """
    import sqlite3

    deadline = time.monotonic() + _OPEN_TIMEOUT_SECONDS
    while True:
        conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            return conn
        except sqlite3.OperationalError as e:
            conn.close()
            if "locked" not in str(e) or time.monotonic() >= deadline:
                raise
        time.sleep(0.02)


# ---------------------------------------------------------------------------
# Counter store (for budgets)
# ---------------------------------------------------------------------------


class CounterStore(ABC):
    """Atomic counters keyed by string."""

    @abstractmethod
    def add(self, key: str, delta: float, limit: float | None = None) -> float | None:
        """Add ``delta`` to the counter at ``key``.

        If ``limit`` is provided and the resulting total would exceed
        ``limit``, do nothing and return ``None``. Otherwise return the new
        total.
        """

    @abstractmethod
    def get(self, key: str) -> float:
        """Return the current value at ``key`` (0.0 if unset)."""

    @abstractmethod
    def reset(self, key: str | None = None) -> None:
        """Reset ``key`` to 0, or every key when ``key`` is ``None``."""

    def reset_prefix(self, prefix: str) -> None:
        """Reset every key that starts with ``prefix``.

        Override this in custom stores. The default can't list keys, so it
        resets the whole store, which is what budgets did before 3.12.
        """
        _log.warning(
            "%s does not implement reset_prefix(); resetting every key",
            type(self).__name__,
        )
        self.reset()

    def close(self) -> None:  # noqa: B027 - optional to override
        """Release any held resources. Default: no-op."""

    def __enter__(self) -> CounterStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class InMemoryCounterStore(CounterStore):
    """Thread-safe in-process dict. Default for budgets."""

    def __init__(self) -> None:
        self._values: dict[str, float] = {}
        self._lock = threading.Lock()

    def add(self, key: str, delta: float, limit: float | None = None) -> float | None:
        with self._lock:
            new = self._values.get(key, 0.0) + delta
            if limit is not None and new > limit:
                return None
            self._values[key] = new
            return new

    def get(self, key: str) -> float:
        with self._lock:
            return self._values.get(key, 0.0)

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._values.clear()
            else:
                self._values.pop(key, None)

    def reset_prefix(self, prefix: str) -> None:
        with self._lock:
            for key in [k for k in self._values if k.startswith(prefix)]:
                del self._values[key]


class SqliteCounterStore(CounterStore):
    """SQLite-backed counters with a single, lock-serialised connection.

    Survives process restarts; safe for a single host. Multi-host deployments
    need a different backend (Redis, etc.). Always call :meth:`close` (or
    use as a context manager) to release the file handle cleanly.
    """

    _SCHEMA = (
        "CREATE TABLE IF NOT EXISTS soweak_counters ("
        "key TEXT PRIMARY KEY, value REAL NOT NULL DEFAULT 0"
        ")"
    )

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        self._closed = False
        # One persistent connection; concurrent operations serialised via lock.
        self._conn = _open_sqlite(self.path)
        self._conn.execute(self._SCHEMA)

    def _check(self) -> None:
        if self._closed:
            raise RuntimeError("SqliteCounterStore is closed")

    def add(self, key: str, delta: float, limit: float | None = None) -> float | None:
        with self._lock:
            self._check()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT value FROM soweak_counters WHERE key = ?", (key,)
                ).fetchone()
                current = float(row[0]) if row else 0.0
                new = current + delta
                if limit is not None and new > limit:
                    self._conn.execute("ROLLBACK")
                    return None
                self._conn.execute(
                    "INSERT INTO soweak_counters(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, new),
                )
                self._conn.execute("COMMIT")
                return new
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get(self, key: str) -> float:
        with self._lock:
            self._check()
            row = self._conn.execute(
                "SELECT value FROM soweak_counters WHERE key = ?", (key,)
            ).fetchone()
            return float(row[0]) if row else 0.0

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            self._check()
            if key is None:
                self._conn.execute("DELETE FROM soweak_counters")
            else:
                self._conn.execute("DELETE FROM soweak_counters WHERE key = ?", (key,))

    def reset_prefix(self, prefix: str) -> None:
        with self._lock:
            self._check()
            self._conn.execute(
                "DELETE FROM soweak_counters WHERE substr(key, 1, ?) = ?",
                (len(prefix), prefix),
            )

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __del__(self) -> None:
        # Best-effort: don't rely on this; explicit close() is preferred.
        try:  # noqa: SIM105 - contextlib may be gone at interpreter exit
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Window store (for rate limits)
# ---------------------------------------------------------------------------


class WindowStore(ABC):
    """Sliding-window event store keyed by string.

    All timestamps in one store must come from the same clock: the built-in
    stores drop events of idle keys once a newer event shows they expired.
    """

    @abstractmethod
    def record(self, key: str, timestamp: float, window_seconds: float) -> int:
        """Add an event at ``timestamp`` and return the count of events
        whose timestamp lies in ``(timestamp - window_seconds, timestamp]``."""

    @abstractmethod
    def count(self, key: str, now: float, window_seconds: float) -> int:
        """Return the count of events in the current trailing window
        without adding a new event."""

    @abstractmethod
    def reset(self, key: str | None = None) -> None: ...

    def close(self) -> None:  # noqa: B027 - optional to override
        """Release any held resources. Default: no-op."""

    def __enter__(self) -> WindowStore:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class InMemoryWindowStore(WindowStore):
    """In-process timestamp lists. Default for rate limits."""

    def __init__(self) -> None:
        self._timestamps: dict[str, list[float]] = {}
        # When each key's last event expires, least recently recorded key first.
        self._expires: dict[str, float] = {}
        self._lock = threading.Lock()

    def record(self, key: str, timestamp: float, window_seconds: float) -> int:
        with self._lock:
            bucket = self._timestamps.setdefault(key, [])
            cutoff = timestamp - window_seconds
            bucket[:] = [t for t in bucket if t > cutoff]
            bucket.append(timestamp)
            expires = timestamp + window_seconds
            self._expires[key] = max(expires, self._expires.pop(key, expires))
            self._prune(timestamp)
            return len(bucket)

    def _prune(self, now: float) -> None:
        for _ in range(_PRUNE_PER_RECORD):
            oldest = next(iter(self._expires), None)
            if oldest is None or self._expires[oldest] > now:
                return
            del self._expires[oldest]
            del self._timestamps[oldest]

    def count(self, key: str, now: float, window_seconds: float) -> int:
        with self._lock:
            bucket = self._timestamps.get(key, [])
            cutoff = now - window_seconds
            return sum(1 for t in bucket if t > cutoff)

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._timestamps.clear()
                self._expires.clear()
            else:
                self._timestamps.pop(key, None)
                self._expires.pop(key, None)


class SqliteWindowStore(WindowStore):
    """SQLite-backed sliding-window store with a single, lock-serialised
    connection."""

    # ``expires`` is NULL in rows written by releases before 3.12. Those rows
    # still count, and go away when their own key next records an event.
    _SCHEMA = (
        "CREATE TABLE IF NOT EXISTS soweak_events ("
        "key TEXT NOT NULL, ts REAL NOT NULL, expires REAL"
        ")",
        "CREATE INDEX IF NOT EXISTS idx_soweak_events_key_ts ON soweak_events(key, ts)",
        "CREATE INDEX IF NOT EXISTS idx_soweak_events_expires ON soweak_events(expires)",
    )

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = _open_sqlite(self.path)
        self._create_schema()

    def _create_schema(self) -> None:
        table, *indexes = self._SCHEMA
        self._conn.execute("BEGIN IMMEDIATE")
        self._conn.execute(table)
        columns = [row[1] for row in self._conn.execute("PRAGMA table_info(soweak_events)")]
        if "expires" not in columns:
            self._conn.execute("ALTER TABLE soweak_events ADD COLUMN expires REAL")
        for index in indexes:
            self._conn.execute(index)
        self._conn.execute("COMMIT")

    def _check(self) -> None:
        if self._closed:
            raise RuntimeError("SqliteWindowStore is closed")

    def record(self, key: str, timestamp: float, window_seconds: float) -> int:
        cutoff = timestamp - window_seconds
        with self._lock:
            self._check()
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "DELETE FROM soweak_events WHERE key = ? AND ts <= ?",
                    (key, cutoff),
                )
                self._conn.execute(
                    "DELETE FROM soweak_events WHERE rowid IN "
                    "(SELECT rowid FROM soweak_events WHERE expires <= ? LIMIT ?)",
                    (timestamp, _PRUNE_PER_RECORD),
                )
                self._conn.execute(
                    "INSERT INTO soweak_events(key, ts, expires) VALUES(?, ?, ?)",
                    (key, timestamp, timestamp + window_seconds),
                )
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM soweak_events WHERE key = ? AND ts > ?",
                    (key, cutoff),
                ).fetchone()
                self._conn.execute("COMMIT")
                return int(row[0]) if row else 0
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def count(self, key: str, now: float, window_seconds: float) -> int:
        cutoff = now - window_seconds
        with self._lock:
            self._check()
            row = self._conn.execute(
                "SELECT COUNT(*) FROM soweak_events WHERE key = ? AND ts > ?",
                (key, cutoff),
            ).fetchone()
            return int(row[0]) if row else 0

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            self._check()
            if key is None:
                self._conn.execute("DELETE FROM soweak_events")
            else:
                self._conn.execute("DELETE FROM soweak_events WHERE key = ?", (key,))

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __del__(self) -> None:
        try:  # noqa: SIM105 - contextlib may be gone at interpreter exit
            self.close()
        except Exception:
            pass


#: Stores that never wait on I/O. Async code calls any other store in a thread.
IN_MEMORY_STORES = (InMemoryCounterStore, InMemoryWindowStore)


__all__ = [
    "CounterStore",
    "InMemoryCounterStore",
    "InMemoryWindowStore",
    "SqliteCounterStore",
    "SqliteWindowStore",
    "WindowStore",
]
