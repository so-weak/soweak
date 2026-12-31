"""Messages between agents: signed by the sender, verified once by the recipient."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import multiprocessing
import pickle
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pytest

import soweak.messages
from soweak import (
    Context,
    InMemoryAuditLog,
    InMemoryWindowStore,
    JsonLinesAuditLog,
    SecurityError,
    SqliteWindowStore,
    WindowStore,
    authorize,
)
from soweak._signing import Keys, encode
from soweak.memory import MemoryEntry
from soweak.messages import MessageRefused, MessageSigner, MessageVerifier, SignedMessage

KEY = bytes(range(32))
OTHER_KEY = bytes(range(100, 132))
NOW = 1_000_000.0


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        now = NOW

    monkeypatch.setattr(time, "time", lambda: Clock.now)
    return Clock


def verifier(**kw):
    options = {"recipient": "billing", "store": InMemoryWindowStore(), **kw}
    return MessageVerifier(options.pop("keys", {"planner": KEY}), **options)


def message(body="refund 5", recipient="billing", **kw):
    return MessageSigner("planner", KEY).sign(body, recipient=recipient, **kw)


def reason(check, item, **kw):
    """The code of the refusal, or "" when the message is accepted."""
    try:
        check.verify(item, **kw)
    except MessageRefused as refused:
        return refused.reason
    return ""


def changed(msg, **fields):
    return {**msg.to_dict(), **fields}


# --- sending and receiving ---------------------------------------------------


@pytest.mark.parametrize("form", ["object", "dict", "json", "bytes"])
def test_message_survives_any_transport(form, clock):
    sent = message("Überweisung \u2014 5 \u20ac\r\n\x00", conversation_id="c1")
    received = {
        "object": sent,
        "dict": json.loads(json.dumps(sent.to_dict())),
        "json": sent.to_json(),
        "bytes": sent.to_json().encode(),
    }[form]
    got = verifier().verify(received)
    assert got == sent
    assert (got.sender, got.recipient, got.conversation_id) == ("planner", "billing", "c1")
    assert got.sent_at == NOW and len(got.id) == 32


def test_every_message_has_its_own_id(clock):
    check = verifier()
    assert [reason(check, message()) for _ in range(3)] == ["", "", ""]


@pytest.mark.parametrize(
    "fields",
    [
        {"body": "refund 5000"},
        {"body": ""},
        {"id": "0" * 32},
        {"sent_at": int(NOW) + 1},
        {"conversation_id": "c2"},
        {"conversation_id": None},
        {"recipient": "admin"},
        {"signature": "0" * 64},
        {"signature": ""},
        {"signature": "\u00e9"},
    ],
    ids=str,
)
def test_every_field_is_signed(fields, clock):
    msg = message(conversation_id="c1")
    assert reason(verifier(), changed(msg, **fields)) == "changed"
    assert reason(verifier(), dataclasses.replace(msg, **fields)) == "changed"


@pytest.mark.parametrize(
    "item",
    [None, 7, [], {}, "", "hello", "[]", "null", b"\xff", "[" * 100_000, "1" * 5000, object()],
    ids=lambda item: repr(item)[:12],
)
def test_garbage_is_malformed(item):
    assert reason(verifier(), item) == "malformed"


@pytest.mark.parametrize(
    "fields",
    [
        {"sent_at": True},
        {"sent_at": NOW},
        {"sent_at": float("nan")},
        {"sent_at": str(int(NOW))},
        {"sent_at": 2**63},
        {"sent_at": None},
        {"body": None},
        {"body": {"amount": 5}},
        {"body": "\ud800"},
        {"id": 1},
        {"sender": None},
        {"sender": ["planner"]},
        {"signature": None},
    ],
    ids=str,
)
def test_wrong_types_are_malformed(fields, clock):
    assert reason(verifier(), changed(message(), **fields)) == "malformed"


@pytest.mark.parametrize("name", ["sender", "recipient", "body", "id", "sent_at", "key_id"])
def test_missing_fields_are_malformed(name):
    row = message().to_dict()
    del row[name]
    assert reason(verifier(), row) == "malformed"


# --- who may send what to whom -----------------------------------------------


def test_unknown_sender_is_refused():
    stranger = MessageSigner("stranger", OTHER_KEY).sign("hi", recipient="billing")
    assert reason(verifier(), stranger) == "unknown_sender"


def test_sender_can_not_speak_for_another():
    check = verifier(keys={"planner": KEY, "admin": OTHER_KEY})
    as_admin = MessageSigner("admin", KEY).sign("refund 5000", recipient="billing")
    assert reason(check, as_admin) == "unknown_key"
    admin_key_id = MessageSigner("admin", OTHER_KEY).sign("x", recipient="billing").key_id
    assert reason(check, changed(as_admin, key_id=admin_key_id)) == "changed"
    assert reason(check, changed(as_admin, sender="planner")) == "changed"


def test_two_senders_with_one_key_are_an_error():
    for keys in ({"a": KEY, "b": KEY}, {"a": KEY, "b": [OTHER_KEY, KEY]}):
        with pytest.raises(ValueError, match="same key"):
            verifier(keys=keys)


def test_message_for_somebody_else_is_refused():
    assert reason(verifier(), message(recipient="admin")) == "wrong_recipient"


def test_own_message_is_not_accepted_when_it_comes_back():
    """Two agents that share one key for the pair: an echo must not pass as an answer."""
    planner = verifier(keys={"billing": KEY}, recipient="planner")
    sent = message()
    assert reason(planner, sent) == "unknown_sender"
    assert reason(planner, changed(sent, sender="billing", recipient="planner")) == "changed"


def test_message_of_another_conversation_is_refused():
    check, msg = verifier(), message(conversation_id="c1")
    assert reason(check, msg, conversation_id="c2") == "wrong_conversation"
    assert reason(check, message(), conversation_id="c2") == "wrong_conversation"
    assert reason(check, msg, conversation_id="c1") == ""  # the refusal didn't use it up


def test_keys_can_be_replaced(clock):
    check = verifier(keys={"planner": [OTHER_KEY, KEY]})
    new = MessageSigner("planner", OTHER_KEY).sign("hi", recipient="billing")
    assert reason(check, message()) == "" and reason(check, new) == ""
    assert reason(verifier(keys={"planner": OTHER_KEY}), message()) == "unknown_key"


def test_tag_of_a_memory_entry_is_never_valid_for_a_message(clock):
    """The same key and the same values in both: only the kind of record differs."""

    class Same(SignedMessage):
        pass

    class AsMemory(SignedMessage):
        KIND = MemoryEntry.KIND

    msg = message()
    same, as_memory = (Keys(KEY).sign(cls(**msg.to_dict())) for cls in (Same, AsMemory))
    assert same.signature == msg.signature != as_memory.signature
    assert reason(verifier(), changed(msg, signature=as_memory.signature)) == "changed"


def test_different_values_never_have_the_same_bytes():
    values = ["", "1", "a", "as:1", "n0:", "s1:1", "\x00", "\u00e9", "e\u0301", 0, 1, -1, None]
    lists = [c for n in range(4) for c in itertools.product(values, repeat=n)]
    assert len({encode(*c) for c in lists}) == len(lists)


# --- time --------------------------------------------------------------------


def test_age_of_a_message(clock):
    for age, expected in ((0, ""), (60, ""), (61, "too_old"), (-10, ""), (-11, "from_future")):
        clock.now = NOW
        msg = message()
        clock.now = NOW + age
        assert reason(verifier(max_age=60, max_skew=10), msg) == expected, age


@pytest.mark.parametrize("name", ["max_age", "max_skew"])
@pytest.mark.parametrize("value", [-1, True, "60", None, float("nan"), float("inf"), 10**400])
def test_limits_that_would_not_limit_are_errors(name, value):
    with pytest.raises(ValueError, match=name):
        verifier(**{name: value})


# --- replays -----------------------------------------------------------------


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    made = (
        InMemoryWindowStore()
        if request.param == "memory"
        else SqliteWindowStore(tmp_path / "ids.db")
    )
    with made:
        yield made


def test_message_is_accepted_once(store, clock):
    check, msg = verifier(store=store), message()
    assert [reason(check, m) for m in (msg, msg, msg.to_json())] == ["", "replayed", "replayed"]


@pytest.mark.parametrize("skew", [0, 10])
@pytest.mark.parametrize("first", [-10, 0, 0.5, 30, 60])
def test_id_is_kept_for_as_long_as_the_message_is_valid(store, clock, skew, first):
    if first < -skew:
        pytest.skip("not valid yet")
    check, msg = verifier(store=store, max_age=60, max_skew=skew), message()
    clock.now = NOW + first
    assert reason(check, msg) == ""
    for second in range(int(first) + 1, 75):
        clock.now = NOW + second
        assert reason(check, message()) == ""  # other traffic makes the store clean up
        assert reason(check, msg) == ("replayed" if second <= 60 else "too_old"), second


def test_ids_are_forgotten_afterwards(clock):
    store = InMemoryWindowStore()
    check = verifier(store=store, max_age=60, max_skew=0)
    for i in range(500):
        clock.now = NOW + i
        assert reason(check, message()) == ""
    assert len(store._timestamps) < 80


def test_replays_do_not_fill_the_store(store, clock):
    check, msg = verifier(store=store), message()
    recorded = []
    record = store.record
    store.record = lambda *args: recorded.append(1) or record(*args)
    assert [reason(check, msg) for _ in range(20)] == [""] + ["replayed"] * 19
    assert len(recorded) == 1


def test_refused_message_does_not_use_up_its_id(clock):
    check, msg = verifier(), message()
    assert reason(check, changed(msg, body="x")) == "changed"
    assert reason(check, changed(msg, recipient="x")) == "changed"
    assert reason(check, msg) == ""


def test_one_of_many_threads_gets_the_message(store):
    check, msg = verifier(store=store), message()
    barrier = threading.Barrier(16)

    def receive(_):
        barrier.wait()
        return reason(check, msg)

    with ThreadPoolExecutor(16) as pool:
        results = list(pool.map(receive, range(16)))
    assert sorted(results) == [""] + ["replayed"] * 15


def _receive(path, items):
    with SqliteWindowStore(path) as store:
        check = verifier(store=store)
        return [reason(check, item) for item in items]


def test_one_of_several_processes_gets_each_message(tmp_path):
    path = str(tmp_path / "ids.db")
    items = [message(str(i)).to_json() for i in range(20)]
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(4, mp_context=spawn) as pool:
        results = [f.result() for f in [pool.submit(_receive, path, items) for _ in range(4)]]
    for outcomes in zip(*results, strict=True):
        assert sorted(outcomes) == [""] + ["replayed"] * 3


def test_race_in_a_store_that_counts_no_later_events(clock):
    """A store may count only events up to the given time, as its interface says.

    Two processes whose clocks differ a little must still see each other's event.
    """

    class Literal(WindowStore):
        def __init__(self):
            self.events = []

        def record(self, key, timestamp, window_seconds):
            self.events.append((key, timestamp))
            return self._count(key, timestamp, window_seconds)

        def _count(self, key, now, window):
            return sum(k == key and now - window < t <= now for k, t in self.events)

        def count(self, key, now, window_seconds):
            return 0  # both looked before either of them recorded

        def reset(self, key=None):
            self.events.clear()

    store, msg = Literal(), message()
    clock.now = NOW + 5.2
    assert reason(verifier(store=store), msg) == ""
    clock.now = NOW + 5.1
    assert reason(verifier(store=store), msg) == "replayed"


def test_error_of_the_store_refuses_the_message(clock):
    class Broken(InMemoryWindowStore):
        def record(self, *args):
            raise ConnectionError

    with pytest.raises(ConnectionError):
        verifier(store=Broken()).verify(message())


def test_store_must_be_chosen():
    with pytest.raises(TypeError, match="store"):
        MessageVerifier({"planner": KEY}, recipient="billing")
    with pytest.raises(TypeError, match="WindowStore"):
        verifier(store=None)


# --- mistakes ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["", None, 7, b"planner", "\ud800"])
def test_names_must_be_text(name):
    with pytest.raises(ValueError):
        MessageSigner(name, KEY)
    with pytest.raises(ValueError):
        MessageSigner("planner", KEY).sign("x", recipient=name)
    with pytest.raises(ValueError):
        verifier(recipient=name)
    with pytest.raises(ValueError):
        verifier(keys={name: KEY})


def test_body_must_be_text():
    for body in (None, b"x", {"a": 1}, "\ud800"):
        with pytest.raises(ValueError, match="body"):
            message(body)
    with pytest.raises(ValueError):
        message(conversation_id=7)


@pytest.mark.parametrize("key", [b"", b"short", b"\0" * 32, "k" * 32, None])
def test_weak_keys_are_rejected(key):
    with pytest.raises((TypeError, ValueError)):
        MessageSigner("planner", key)
    with pytest.raises((TypeError, ValueError)):
        verifier(keys={"planner": key})


def test_verifier_without_senders_is_an_error():
    with pytest.raises(ValueError):
        verifier(keys={})


# --- audit and secrecy -------------------------------------------------------


def test_every_message_is_logged(tmp_path, clock):
    path = tmp_path / "audit.jsonl"
    with JsonLinesAuditLog(path) as log:
        check = verifier(audit=log)
        msg = message("pay 77")
        for item in (msg, msg, {**msg.to_dict(), "sender": "\ud800\nadmin"}, "x"):
            reason(check, item)
        stranger = MessageSigner("a\nb", OTHER_KEY).sign("x", recipient="billing")
        reason(check, stranger)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["decision"]["action"] for e in events] == ["allow"] + ["block"] * 4
    assert events[0]["decision"]["metadata"] == {"sender": "planner", "id": msg.id}
    found = [e["signals"][0]["metadata"] for e in events[1:]]
    assert [m["rule"] for m in found] == ["replayed", "malformed", "malformed", "unknown_sender"]
    assert found[0]["sender"] == "planner" and found[0]["risks"] == ["ASI07", "ASI03", "MCP07"]
    assert found[3]["sender"] == "a\nb"
    assert "pay 77" not in path.read_text()


def test_log_has_the_context_of_the_request(clock):
    log = InMemoryAuditLog()  # an empty log is falsy
    with authorize(Context(request_id="r1", user_id="alice")):
        verifier(audit=log).verify(message())
    assert [(e.request_id, e.user_id) for e in log.events] == [("r1", "alice")]


def test_nothing_private_in_reprs_or_messages(clock):
    signer, check, msg = MessageSigner("planner", KEY), verifier(), message("pay 77")
    with pytest.raises(MessageRefused) as refused:
        check.verify(changed(msg, body="pay 78"))
    shown = [repr(x) for x in (signer, check, msg, signer.__dict__, check.__dict__)]
    shown += [str(refused.value), repr(refused.value), repr(refused.value.decision)]
    for text in shown:
        assert "pay 7" not in text and msg.signature not in text
        assert repr(KEY)[2:-1] not in text and KEY.hex() not in text


def test_refusal_is_a_security_error_that_can_cross_a_process_boundary():
    with pytest.raises(SecurityError) as refused:
        verifier().verify({})
    copy = pickle.loads(pickle.dumps(refused.value))
    assert (copy.reason, str(copy)) == ("malformed", str(refused.value))


# --- async -------------------------------------------------------------------


def test_async_verify_does_not_block_the_loop():
    class Slow(InMemoryWindowStore):
        def record(self, *args):
            time.sleep(0.2)
            return super().record(*args)

    check, msg = verifier(store=Slow()), message()
    longest = 0.0

    async def watch():
        nonlocal longest
        while True:
            start = time.perf_counter()
            await asyncio.sleep(0.005)
            longest = max(longest, time.perf_counter() - start)

    async def main():
        watcher = asyncio.create_task(watch())
        results = await asyncio.gather(
            *(check.averify(msg) for _ in range(5)), return_exceptions=True
        )
        watcher.cancel()
        assert sum(isinstance(r, SignedMessage) for r in results) == 1
        assert sum(isinstance(r, MessageRefused) for r in results) == 4

    asyncio.run(main())
    assert longest < 0.15


def test_example_in_the_documentation_works():
    lines = soweak.messages.__doc__.split("Example::\n")[1].splitlines()
    example = itertools.takewhile(lambda line: not line or line.startswith("    "), lines)
    namespace = {}
    exec("\n".join(line[4:] for line in example), namespace)
    assert namespace["refused"] == ["changed", "replayed"]
