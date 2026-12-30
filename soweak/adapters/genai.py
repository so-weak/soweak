"""Google Gen AI adapter (the current ``google-genai`` SDK).

Install with ``pip install soweak[genai]``. For the retired
``google-generativeai`` SDK see :mod:`soweak.adapters.gemini`.
"""

from __future__ import annotations

from typing import Any

from soweak.adapters._google import ResponseStream, scan_response
from soweak.adapters._guard import (
    ContextSource,
    Forwarding,
    Guard,
    RequestScanner,
    read,
    require_version,
    unchanged,
)
from soweak.adapters.errors import SecurityError
from soweak.core.pipeline import Pipeline
from soweak.core.types import Context

try:  # pragma: no cover - optional dep
    from google.genai.chats import AsyncChats, Chats
    from google.genai.models import AsyncModels, Models
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "this integration requires `google-genai>=1.50`; install with: pip install soweak[genai]"
    ) from e


require_version("google-genai", "1.50", extra="genai")


class SecureGenAI(Forwarding):
    """Wraps a ``google.genai.Client`` and applies a soweak Pipeline to it.

    Example::

        from google import genai
        from soweak.adapters.genai import SecureGenAI

        client = SecureGenAI(genai.Client(), pipeline=my_pipeline)
        resp = client.models.generate_content(model="gemini-4-hydrogen", contents="...")

    Guards ``models.generate_content``, ``models.generate_content_stream`` and
    ``chats``, and the same under ``client.aio``. Python functions passed as
    tools are run by the SDK itself; each call is checked at the tool-call
    boundary *before* the function runs, and its result at the input boundary.

    ``context``, ``scan_every_chars`` and ``holdback_chars`` work as in
    :class:`~soweak.adapters.openai.SecureOpenAI`. ``system_instruction`` is
    your own text and isn't scanned. Images, video, batches, caches and live
    sessions are refused, and so are MCP sessions passed as tools; use
    :attr:`unguarded` for those.
    """

    _forward = frozenset({"close", "files", "operations", "tunings"})

    def __init__(
        self,
        client: Any,
        pipeline: Pipeline,
        *,
        context: ContextSource = None,
        scan_every_chars: int = 200,
        holdback_chars: int = 100,
    ) -> None:
        self._raw = client
        guard = Guard(pipeline, context, scan_every_chars, holdback_chars)
        self.models = _Models(client.models, guard, owner=client)
        self.chats = Chats(modules=self.models)
        self.aio = _Aio(client.aio, guard, owner=client)

    @property
    def unguarded(self) -> Any:
        """The original client, without any scanning."""
        return self._raw


class _Aio(Forwarding):
    _forward = frozenset({"aclose", "files", "operations", "tunings"})

    def __init__(self, aio: Any, guard: Guard, owner: Any) -> None:
        self._raw = aio
        self.models = _AsyncModels(aio.models, guard, owner)
        self.chats = AsyncChats(modules=self.models)


def _call(guard: Guard, method: Any, kwargs: dict[str, Any], stream: bool) -> Any:
    ctx = guard.context(kwargs.pop("soweak_context", None))
    kwargs["config"] = _with_checked_tools(kwargs.get("config"), guard, ctx)
    return guard.call(
        method,
        (),
        {**kwargs, "soweak_context": ctx},
        request=lambda sent: RequestScanner().fields(sent, "contents"),
        response=scan_response,
        stream=ResponseStream if stream else None,
    )


def _with_checked_tools(config: Any, guard: Guard, ctx: Context) -> Any:
    is_dict = isinstance(config, dict)
    if read(config, "should_return_http_response"):
        raise ValueError(
            "soweak can't check a raw HTTP response; "
            "leave out should_return_http_response, or use client.unguarded"
        )
    tools = read(config, "tools")
    if any(hasattr(t, "call_tool") for t in tools or []):
        raise ValueError(
            "the SDK calls the tools of an MCP session by itself, before soweak can check them; "
            "pass Python functions that call the session instead"
        )
    if not tools or not any(callable(t) for t in tools):
        return config
    checked = [guard.wrap_tool(t, ctx) if callable(t) else t for t in tools]
    if is_dict:
        return {**config, "tools": checked}
    return config.model_copy(update={"tools": checked})


def _count(guard: Guard, method: Any, kwargs: dict[str, Any]) -> Any:
    return guard.call(
        method,
        (),
        kwargs,
        request=lambda sent: RequestScanner(count=False).fields(sent, "contents"),
        response=unchanged,
    )


#: SDK methods that don't generate anything and are inherited as they are.
_INHERITED = frozenset({"delete", "embed_content", "get", "list", "update", "vertexai"})


def _refuse_the_rest(cls: type) -> type:
    """Refuse every inherited method that isn't guarded or known to be harmless.

    That includes methods that future SDK releases add.
    """
    for name in dir(cls):
        if not name.startswith("_") and name not in _INHERITED and name not in vars(cls):

            def refuse(self: Any, name: str = name) -> Any:
                raise AttributeError(
                    f"soweak does not guard {name!r}; use client.unguarded.models.{name}() "
                    f"to call it without a policy"
                )

            setattr(cls, name, property(refuse))
    return cls


# Subclasses, because the SDK's chat sessions check for these exact types.


@_refuse_the_rest
class _Models(Models):
    def __init__(self, models: Any, guard: Guard, owner: Any) -> None:
        super().__init__(models._api_client)
        self._guard = guard
        self._owner = owner  # some SDK releases close a client that nobody refers to

    def generate_content(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return _call(self._guard, super().generate_content, kwargs, stream=False)

    def generate_content_stream(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return _call(self._guard, super().generate_content_stream, kwargs, stream=True)

    def count_tokens(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return _count(self._guard, super().count_tokens, kwargs)

    def compute_tokens(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return _count(self._guard, super().compute_tokens, kwargs)


@_refuse_the_rest
class _AsyncModels(AsyncModels):
    def __init__(self, models: Any, guard: Guard, owner: Any) -> None:
        super().__init__(models._api_client)
        self._guard = guard
        self._owner = owner  # some SDK releases close a client that nobody refers to

    async def generate_content(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return await _call(self._guard, super().generate_content, kwargs, stream=False)

    async def generate_content_stream(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return await _call(self._guard, super().generate_content_stream, kwargs, stream=True)

    async def count_tokens(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return await _count(self._guard, super().count_tokens, kwargs)

    async def compute_tokens(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return await _count(self._guard, super().compute_tokens, kwargs)


__all__ = ["SecureGenAI", "SecurityError"]
