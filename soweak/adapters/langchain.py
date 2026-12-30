"""LangChain adapter.

Install with ``pip install soweak[langchain]``.

* :func:`guard_runnable` is a step you put in a chain. It can block and it can
  rewrite, so it is the one to use for redaction.
* :class:`SoweakCallbackHandler` watches model calls, tools and retrievers. It
  can only block: LangChain gives callbacks no way to change what is sent.
"""

from __future__ import annotations

import json
from datetime import date, time, timedelta
from numbers import Number
from typing import Any
from uuid import UUID

from soweak.adapters._guard import (
    _CONTENT_KEYS,
    ContextSource,
    Guard,
    RequestScanner,
    Steps,
    refuse,
    require_version,
    tool_call,
)
from soweak.adapters.errors import SecurityError
from soweak.core.content import (
    CannotRewrite,
    document_text,
    join_documents,
    render_tool_call,
    with_document_text,
)
from soweak.core.enforcer import Decision
from soweak.core.pipeline import Pipeline
from soweak.core.types import Boundary, Context, Payload

try:  # pragma: no cover - optional dep
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import BaseMessage
    from langchain_core.prompt_values import ChatPromptValue, PromptValue, StringPromptValue
    from langchain_core.runnables import RunnableLambda
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "langchain integration requires `langchain-core>=0.3`; "
        "install with: pip install soweak[langchain]"
    ) from e

require_version("langchain-core", "0.3", extra="langchain")

_PLACEHOLDER = "[REDACTED]"

#: A reply can also have text in these: what the model thought, or said aloud.
_REPLY_KEYS = _CONTENT_KEYS | {"audio", "reasoning", "reasoning_content", "thinking", "transcript"}


def guard_runnable(
    pipeline: Pipeline,
    boundary: Boundary = Boundary.INPUT,
    on_block: str = "raise",
    *,
    context: ContextSource = None,
) -> RunnableLambda:
    """Return a ``Runnable`` that runs ``pipeline`` on whatever passes through.

    Accepts strings, messages, prompt values, documents, pydantic models
    (structured output), and lists or dicts of those, and returns the same type
    with redactions applied. Numbers, dates and ``None`` pass through; anything
    else raises ``TypeError``, because it can't be checked. At
    ``Boundary.RETRIEVAL`` it takes the list of documents that a retriever
    returns. At ``Boundary.OUTPUT``, a message's tool calls are checked by the
    ``TOOL_CALL`` rules.

    ``on_block`` controls behaviour when the pipeline blocks:

    * ``"raise"`` (default): raise :class:`SecurityError`
    * ``"redact"``: remove the text that caused the block and check again;
      raise if that isn't enough
    * ``"drop"``: return ``None``
    """
    if on_block not in ("raise", "redact", "drop"):
        raise ValueError(f"on_block must be 'raise', 'redact' or 'drop', got {on_block!r}")
    if boundary not in (Boundary.INPUT, Boundary.OUTPUT, Boundary.RETRIEVAL):
        raise ValueError(f"unsupported boundary for runnable: {boundary}")
    guard = Guard(pipeline, context)

    def scan(value: Any) -> Steps[Any]:
        if boundary is Boundary.RETRIEVAL:
            return _documents(list(value), redact_blocked=on_block == "redact")
        return _rewrite(value, _Text(boundary, redact_blocked=on_block == "redact"))

    def check(value: Any) -> Any:
        try:
            return guard.run(scan(value), guard.context())
        except SecurityError:
            if on_block == "drop":
                return None
            raise

    async def acheck(value: Any) -> Any:
        try:
            return await guard.arun(scan(value), guard.context())
        except SecurityError:
            if on_block == "drop":
                return None
            raise

    return RunnableLambda(check, afunc=acheck, name="soweak_guard")


class _Text(RequestScanner):
    """Scans text at a given boundary, optionally removing what gets blocked."""

    def __init__(self, boundary: Boundary, redact_blocked: bool) -> None:
        super().__init__()
        self.boundary = boundary
        self._redact_blocked = redact_blocked
        if boundary is Boundary.OUTPUT:
            self.content_keys = _REPLY_KEYS

    def text(self, text: str) -> Steps[str]:
        metadata = {"part": self._parts} if self._parts else {}
        self._parts += 1
        try:
            decision = yield Payload(self.boundary, text=text, metadata=metadata)
        except SecurityError as error:
            if not self._redact_blocked:
                raise
            text = _without_matches(text, error)
            decision = yield Payload(self.boundary, text=text, metadata={"part": self._parts})
        return decision.payload.text


def _without_matches(text: str, error: SecurityError) -> str:
    """``text`` without what got it blocked. If nothing matched, it is unchanged
    and the second check blocks it again."""
    matches = {s.matched_text for s in error.signals if s.matched_text}
    for match in sorted(matches, key=len, reverse=True):
        text = text.replace(match, _PLACEHOLDER)
    return text


def _documents(documents: list[Any], redact_blocked: bool) -> Steps[list[Any]]:
    try:
        decision = yield Payload(Boundary.RETRIEVAL, text=join_documents(documents), raw=documents)
    except SecurityError as error:
        if not redact_blocked:
            raise
        try:
            documents = [
                with_document_text(d, _without_matches(document_text(d), error)) for d in documents
            ]
        except CannotRewrite:
            raise error from None
        text = join_documents(documents)
        decision = yield Payload(Boundary.RETRIEVAL, text=text, raw=documents, metadata={"part": 1})
    new: list[Any] = decision.payload.raw
    return new


def _rewrite_message(message: BaseMessage, scanner: _Text) -> Steps[BaseMessage]:
    update: dict[str, Any] = {}
    content = yield from scanner.walk(message.content)
    if content is not message.content:
        update["content"] = content
    if scanner.boundary is Boundary.OUTPUT:
        extra = yield from _rewrite_extra(message.additional_kwargs, scanner)
        if extra is not message.additional_kwargs:
            update["additional_kwargs"] = extra
        update.update((yield from _rewrite_calls(message, content, extra)))
    if not update:
        return message
    # Log probabilities repeat the text token by token.
    metadata = getattr(message, "response_metadata", None) or {}
    update["response_metadata"] = {k: v for k, v in metadata.items() if k != "logprobs"}
    return message.model_copy(update=update)


def _rewrite_extra(extra: dict[str, Any], scanner: _Text) -> Steps[dict[str, Any]]:
    """What the provider sent besides the content, such as its reasoning."""
    changed: dict[str, Any] = {}
    for key, value in extra.items():
        if "call" in key or key.endswith(("signature", "id")):
            continue  # calls are checked as calls; the others are no text
        new = yield from scanner.walk(value)
        if new is not value:
            # The recording still says what the transcript said.
            changed[key] = {**new, "data": ""} if key == "audio" else new
    return {**extra, **changed} if changed else extra


def _rewrite_calls(message: BaseMessage, content: Any, extra: dict[str, Any]) -> Steps[Any]:
    """The fields of ``message`` that have to change if its tool calls do."""
    fields = ("tool_calls", "invalid_tool_calls")  # invalid: the arguments are no JSON
    calls = [(f, call) for f in fields for call in getattr(message, f, None) or []]
    checked = []
    for field, call in calls:
        arguments = yield from tool_call(call["name"] or "", call["args"] or {})
        checked.append((field, {**call, "args": arguments} if arguments else call))
    if checked == calls:
        return {}
    update: dict[str, Any] = {f: [call for of, call in checked if of == f] for f in fields}
    # The provider's own copies of the calls.
    update["additional_kwargs"] = {k: v for k, v in extra.items() if "call" not in k}
    new = {call["id"]: call["args"] for _, call in checked if call.get("id")}
    if isinstance(content, list):
        update["content"] = [_with_arguments(block, new) for block in content]
    chunks = getattr(message, "tool_call_chunks", None)
    if chunks:  # adding the next chunk makes the calls from these again
        update["tool_call_chunks"] = [
            {
                "type": "tool_call_chunk",
                "name": call["name"],
                "args": _as_json(call["args"]),
                "id": call["id"],
                "index": chunks[i].get("index", i) if len(chunks) == len(checked) else i,
            }
            for i, (_, call) in enumerate(checked)
        ]
    return update


def _with_arguments(block: Any, arguments: dict[str, Any]) -> Any:
    """A content block that repeats a tool call, with the checked arguments."""
    if not isinstance(block, dict):
        return block
    call_id = block.get("call_id") or block.get("id")
    if call_id not in arguments:
        return block
    new = arguments[call_id]
    update = {k: new for k in ("args", "input") if k in block}
    update.update({k: _as_json(new) for k in ("arguments", "partial_json") if k in block})
    return {**block, **update}


def _as_json(arguments: Any) -> str:
    return arguments if isinstance(arguments, str) else json.dumps(arguments)


def _prompt(messages: list[BaseMessage]) -> Steps[None]:
    """Scan everything in ``messages`` that the model is going to read."""
    scanner = _Text(Boundary.INPUT, redact_blocked=False)
    for message in messages:
        yield from scanner.walk(message.content)
        calls = getattr(message, "tool_calls", None)
        if calls:
            yield from scanner.walk([call["args"] for call in calls], every_key=True)
        else:
            yield from scanner.walk(message.additional_kwargs)
    if not scanner._parts:  # images only, say: budgets and limits still apply
        yield from scanner.text("")


#: Values that can't carry text for the model.
_PLAIN = (type(None), Number, date, time, timedelta, UUID)


def _rewrite(value: Any, scanner: _Text) -> Steps[Any]:
    if isinstance(value, BaseMessage):
        return (yield from _rewrite_message(value, scanner))
    if isinstance(value, StringPromptValue):
        return StringPromptValue(text=(yield from scanner.walk(value.text)))
    if isinstance(value, PromptValue):
        return ChatPromptValue(messages=(yield from _rewrite(value.to_messages(), scanner)))
    if isinstance(value, dict):
        rewritten = {}
        for key, item in value.items():
            rewritten[key] = yield from _rewrite(item, scanner)
        return rewritten
    if isinstance(value, (list, tuple)):
        items = []
        for item in value:
            items.append((yield from _rewrite(item, scanner)))
        return items if isinstance(value, list) else tuple(items)
    if isinstance(value, str):
        return (yield from scanner.walk(value))
    if isinstance(value, _PLAIN):
        return value
    if isinstance(getattr(value, "page_content", None), str):
        return with_document_text(value, (yield from scanner.walk(value.page_content)))
    if hasattr(value, "model_dump"):
        fields = value.model_dump()
        new = yield from scanner.walk(fields, every_key=True)
        return value if new is fields else type(value).model_validate(new)
    raise TypeError(
        f"guard_runnable can't check a value of type {type(value).__name__!r}; "
        f"put it after the step that turns this into text"
    )


class SoweakCallbackHandler(BaseCallbackHandler):
    """Block model calls, tool calls and retrieved documents from a callback.

    A callback can stop a call but can't edit it. If the policy *redacts*
    something here, the unredacted original would still be sent, so that is
    treated as a block. Put :func:`guard_runnable` in the chain to redact.

    When the model streams, a callback sees the reply only once it is complete,
    after its tokens were passed on. Use ``guard_runnable(...,
    Boundary.OUTPUT)`` after the model if that matters.

    With ``raise_on_block=False`` nothing is ever stopped; decisions only go to
    the pipeline's audit log.
    """

    # Run inside the event loop's own context, so ``authorize()`` is visible.
    run_inline = True

    def __init__(
        self,
        pipeline: Pipeline,
        raise_on_block: bool = True,
        *,
        context: ContextSource = None,
    ) -> None:
        self._guard = Guard(pipeline, context)
        # LangChain logs and swallows handler errors unless this is set.
        self.raise_error = raise_on_block

    def _check(self, payload: Payload, ctx: Context) -> None:
        decision: Decision = self._guard.pipeline.run(payload, ctx)
        if not self.raise_error:
            return
        if not decision.allowed:
            raise SecurityError(decision)
        if decision.payload.text != payload.text:
            raise refuse(
                decision,
                "the policy redacts this, but a LangChain callback can't change what is sent; "
                "use guard_runnable in the chain",
            )

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        ctx = self._guard.context()
        for i, prompt in enumerate(prompts):
            metadata = {"part": i} if i else {}
            self._check(Payload(Boundary.INPUT, text=prompt, metadata=metadata), ctx)

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[list[BaseMessage]], **kwargs: Any
    ) -> None:
        # Without this, LangChain passes on_llm_start a summary of the messages
        # that leaves out documents, search results and the like.
        for conversation in messages:
            self._check_all(_prompt(conversation), self._guard.context())

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        ctx = self._guard.context()
        for group in getattr(response, "generations", []):
            for generation in group:
                message = getattr(generation, "message", None)
                text = getattr(generation, "text", None)
                if message is not None:
                    scanner = _Text(Boundary.OUTPUT, redact_blocked=False)
                    self._check_all(_rewrite_message(message, scanner), ctx)
                elif text:
                    self._check(Payload(Boundary.OUTPUT, text=text), ctx)

    def _check_all(self, steps: Steps[Any], ctx: Context) -> None:
        """Check every payload of ``steps``; a callback can't use what they return."""
        try:
            payload = next(steps)
            while True:
                self._check(payload, ctx)
                payload = steps.send(Decision.allow(payload))
        except StopIteration:
            pass

    def on_tool_start(self, serialized: dict[str, Any], input_str: str, **kwargs: Any) -> None:
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        arguments = kwargs.get("inputs") or {"input": input_str}
        self._check_tool(name, arguments, self._guard.context())

    def on_retriever_end(self, documents: Any, **kwargs: Any) -> None:
        docs = list(documents)
        payload = Payload(Boundary.RETRIEVAL, text=join_documents(docs), raw=docs)
        self._check(payload, self._guard.context())

    def _check_tool(self, name: str, arguments: dict[str, Any], ctx: Context) -> None:
        raw = {"tool": name, "arguments": arguments}
        text = render_tool_call(name, arguments)
        self._check(Payload(Boundary.TOOL_CALL, text=text, raw=raw), ctx)


__all__ = ["SecurityError", "SoweakCallbackHandler", "guard_runnable"]
