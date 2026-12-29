"""Google Gen AI adapter (the current ``google-genai`` SDK).

Install with ``pip install soweak[genai]``. For the retired
``google-generativeai`` SDK see :mod:`soweak.adapters.gemini`.
"""

from __future__ import annotations

from typing import Any

from soweak.adapters._google import ResponseStream, scan_response
from soweak.adapters._guard import ContextSource, Forwarding, Guard, RequestScanner
from soweak.adapters.errors import SecurityError
from soweak.core.pipeline import Pipeline
from soweak.core.types import Context

try:  # pragma: no cover - optional dep
    from google.genai.chats import AsyncChats, Chats
    from google.genai.models import AsyncModels, Models
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "this integration requires `google-genai>=1.0`; install with: pip install soweak[genai]"
    ) from e


class SecureGenAI(Forwarding):
    """Wraps a ``google.genai.Client`` and applies a soweak Pipeline to it.

    Example::

        from google import genai
        from soweak.adapters.genai import SecureGenAI

        client = SecureGenAI(genai.Client(), pipeline=my_pipeline)
        resp = client.models.generate_content(model="gemini-2.5-flash", contents="...")

    Guards ``models.generate_content``, ``models.generate_content_stream`` and
    ``chats``, and the same under ``client.aio``. Python functions passed as
    tools are run by the SDK itself; each call is checked at the tool-call
    boundary *before* the function runs, and its result at the input boundary.

    ``context`` works as in :class:`~soweak.adapters.openai.SecureOpenAI`.
    ``system_instruction`` is your own text and isn't scanned. Live sessions
    and other generation APIs are refused; use :attr:`unguarded` for those.
    """

    _forward = frozenset({"batches", "caches", "close", "files", "operations", "tunings"})

    def __init__(
        self, client: Any, pipeline: Pipeline, *, context: ContextSource = None
    ) -> None:
        self._raw = client
        guard = Guard(pipeline, context)
        self.models = _Models(client.models, guard)
        self.chats = Chats(modules=self.models)
        self.aio = _Aio(client.aio, guard)

    @property
    def unguarded(self) -> Any:
        """The original client, without any scanning."""
        return self._raw


class _Aio(Forwarding):
    _forward = frozenset({"aclose", "batches", "caches", "files", "operations", "tunings"})

    def __init__(self, aio: Any, guard: Guard) -> None:
        self._raw = aio
        self.models = _AsyncModels(aio.models, guard)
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
    tools = config.get("tools") if is_dict else getattr(config, "tools", None)
    if not tools or not any(callable(t) for t in tools):
        return config
    checked = [guard.wrap_tool(t, ctx) if callable(t) else t for t in tools]
    if is_dict:
        return {**config, "tools": checked}
    return config.model_copy(update={"tools": checked})


# Subclasses, because the SDK's chat sessions check for these exact types.


class _Models(Models):
    def __init__(self, models: Any, guard: Guard) -> None:
        super().__init__(models._api_client)
        self._guard = guard

    def generate_content(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return _call(self._guard, super().generate_content, kwargs, stream=False)

    def generate_content_stream(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return _call(self._guard, super().generate_content_stream, kwargs, stream=True)


class _AsyncModels(AsyncModels):
    def __init__(self, models: Any, guard: Guard) -> None:
        super().__init__(models._api_client)
        self._guard = guard

    async def generate_content(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return await _call(self._guard, super().generate_content, kwargs, stream=False)

    async def generate_content_stream(self, **kwargs: Any) -> Any:  # type: ignore[override]
        return await _call(self._guard, super().generate_content_stream, kwargs, stream=True)


__all__ = ["SecureGenAI", "SecurityError"]
