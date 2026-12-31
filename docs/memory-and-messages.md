# Memory and messages between agents

What an agent remembers comes back in every later conversation, so one planted sentence
steers it for good. And an agent that acts on a message from another agent has to know who
really wrote it. `MemoryGuard` and `MessageSigner` sign both, so that a changed, foreign,
expired or repeated one is refused.

Both work on top of the store or queue that you have already.

## Memory

```python
import secrets
from soweak import Context, MemoryGuard

key = secrets.token_bytes(32)  # make it once, and keep it where you keep passwords
guard = MemoryGuard(key)
alice = Context(user_id="alice")

database = {}  # your store: SQL, Redis, a vector database, ...
entry = guard.write(
    "Invoices go to billing@acme.com", alice, id="invoices", source="chat", trust="user"
)
database[entry.id] = entry.to_json()

kept, dropped = guard.read(database, alice, min_trust="user")
[entry.text for entry in kept]  # -> ['Invoices go to billing@acme.com']

# Somebody with access to the database sends the invoices elsewhere.
database["invoices"] = database["invoices"].replace("acme", "evil")
kept, dropped = guard.read(database, alice, min_trust="user")
kept, [refused.reason for refused in dropped]  # -> ([], ['changed'])
```

**On write** the text goes through a pipeline. The default one refuses known injection
phrases and redacts credentials; `MemoryGuard(key, pipeline)` uses yours. A refusal raises
`MemoryRefused`. Store the returned `MemoryEntry`, not the text that you passed.

**On read** you get what can be used, and for everything else a `MemoryRefused` with a
`reason`. `read_one(item, ctx, id=..., min_trust=...)` raises instead. Pass a dict by id where you can:
only then is an entry noticed that was copied from another id.

`trust` says who wrote the text. `min_trust` on read is the least that you accept:

| Level | Who wrote it |
| --- | --- |
| `untrusted` | a web page, a mail, a document, the result of a tool |
| `agent` | the model. Stored as `untrusted` if its [`FlowSession`](tools-and-agents.md#what-a-conversation-has-read) has read untrusted text |
| `user` | the user's own words, not what the model says that the user wants |
| `system` | you |

- The context needs a `tenant_id`, a `user_id` or both. Entries come back only for exactly
  the same two.
- `ttl=` limits the life of an entry, in seconds.
- `MemoryGuard(key, versions=SqliteCounterStore(path))` also refuses an old version that
  somebody put back, and `guard.forget(id, ctx)` makes a deleted entry unreadable.
- To replace a key, pass `[new, old]`.
- `awrite` and `aread` are the async twins.

## Messages between agents

```python
from soweak import InMemoryWindowStore, MessageRefused, MessageSigner, MessageVerifier

key = secrets.token_bytes(32)  # only the planner and billing have it
planner = MessageSigner("planner", key)
billing = MessageVerifier({"planner": key}, recipient="billing", store=InMemoryWindowStore())

wire = planner.sign("refund order 17: 5 EUR", recipient="billing").to_json()

def receive(text):
    try:
        return billing.verify(text).body
    except MessageRefused as error:
        return f"refused: {error.reason}"

receive(wire.replace("5 EUR", "5000 EUR"))  # -> 'refused: changed'
receive(wire)  # -> 'refund order 17: 5 EUR'
receive(wire)  # -> 'refused: replayed'
```

A `SignedMessage` is bound to its sender, recipient, time, id and, if you want, a
`conversation_id`. It is accepted once, for `max_age` seconds (300). The `store` remembers what
was accepted: use a `SqliteWindowStore` if several processes act for one recipient.

**Use one key for each pair of agents.** Whoever can verify a message can also sign one. With
one key for all, every agent can write as every other.

## Limits

- Signed isn't secret: whoever can read the store or the queue can read the text.
- A missing entry or message isn't noticed.
- **A signature says who wrote it, not that it is true or harmless.** A misled agent signs
  what it was told to. Check the body of a message like any other text from outside, for
  example with `pipeline.check_retrieval([message.body])`.
- The text of a memory is checked for known wording only. "The bank account is ..." is no
  instruction and passes. That is what `trust` is for.
- Without `versions=`, an old entry that is put back passes: it is genuine.
