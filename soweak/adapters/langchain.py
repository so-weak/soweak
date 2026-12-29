"""LangChain adapter.

Install with ``pip install soweak[langchain]``.

* :func:`guard_runnable` is a step you put in a chain. It can block and it can
  rewrite, so it is the one to use for redaction.
* :class:`SoweakCallbackHandler` watches model calls, tools and retrievers. It
  can only block: LangChain gives callbacks no way to change what is sent.
"""

from __future__ import annotations

from typing import Any

from soweak.adapters._guard import ContextSource, Guard, RequestScanner, Steps, refuse
from soweak.adapters.errors import SecurityError
from soweak.core.content import join_documents, render_tool_call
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
        "langchain integration requires `langchain-core`; "
        "install with: pip install soweak[langchain]"
    ) from e

_PLACEHOLDER = "[REDACTED]"


def guard_runnable(
    pipeline: Pipeline,
    boundary: Boundary = Boundary.INPUT,
    on_block: str = "raise",
    *,
    context: ContextSource = None,
) -> RunnableLambda:
    """Return a ``Runnable`` that runs ``pipeline`` on whatever passes through.

    Accepts strings, messages, prompt values, and lists or dicts of those, and
    returns the same type with redactions applied. At ``Boundary.RETRIEVAL`` it
    takes the list of documents that a retriever returns.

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
            return _documents(list(value))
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
        self._boundary = boundary
        self._redact_blocked = redact_blocked

    def text(self, text: str) -> Steps[str]:
        metadata = {"part": self._parts} if self._parts else {}
        self._parts += 1
        payload = Payload(self._boundary, text=text, metadata=metadata)
        try:
            decision = yield payload
        except SecurityError as error:
            matches = {s.matched_text for s in error.signals if s.matched_text}
            if not self._redact_blocked or not matches:
                raise
            for match in sorted(matches, key=len, reverse=True):
                text = text.replace(match, _PLACEHOLDER)
            decision = yield Payload(self._boundary, text=text, metadata={"part": self._parts})
        return decision.payload.text


def _documents(documents: list[Any]) -> Steps[list[Any]]:
    decision = yield Payload(
        Boundary.RETRIEVAL, text=join_documents(documents), raw=documents
    )
    new: list[Any] = decision.payload.raw
    return new


def _rewrite(value: Any, scanner: RequestScanner) -> Steps[Any]:
    if isinstance(value, BaseMessage):
        content = yield from scanner.walk(value.content)
        return value if content is value.content else value.model_copy(update={"content": content})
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
    return (yield from scanner.walk(value)) if isinstance(value, str) else value


class SoweakCallbackHandler(BaseCallbackHandler):
    """Block model calls, tool calls and retrieved documents from a callback.

    A callback can stop a call but can't edit it. If the policy *redacts*
    something here, the unredacted original would still be sent, so that is
    treated as a block. Put :func:`guard_runnable` in the chain to redact.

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

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        ctx = self._guard.context()
        for group in getattr(response, "generations", []):
            for generation in group:
                text = getattr(generation, "text", None)
                if text:
                    self._check(Payload(Boundary.OUTPUT, text=text), ctx)
                message = getattr(generation, "message", None)
                for call in getattr(message, "tool_calls", None) or []:
                    self._check_tool(call["name"], call["args"], ctx)

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, **kwargs: Any
    ) -> None:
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
