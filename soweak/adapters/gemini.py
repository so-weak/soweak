"""Adapter for the retired ``google-generativeai`` SDK.

Install with ``pip install soweak[google]``.

Google ended support for ``google-generativeai`` on 30 November 2025. New code
should use ``google-genai`` with :class:`soweak.adapters.genai.SecureGenAI`.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import Any

from soweak.adapters._google import ResponseStream, scan_response
from soweak.adapters._guard import ContextSource, Guard, RequestScanner, Steps, require_version
from soweak.adapters.errors import SecurityError
from soweak.core.pipeline import Pipeline

try:  # pragma: no cover - optional dep
    with warnings.catch_warnings():
        # The SDK announces its own retirement on import; the docstring says it.
        warnings.simplefilter("ignore", FutureWarning)
        import google.generativeai as genai  # noqa: F401
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "gemini integration requires `google-generativeai>=0.8`; "
        "install with: pip install soweak[google]"
    ) from e


require_version("google-generativeai", "0.8", extra="google")


class SecureGemini:
    """Wrap a Gemini ``GenerativeModel`` with a soweak Pipeline.

    ``context``, ``scan_every_chars`` and ``holdback_chars`` work as in
    :class:`~soweak.adapters.openai.SecureOpenAI`. With ``stream=True``, iterate
    over the result; ``.text`` and ``.resolve()`` would return the unchecked reply.
    """

    def __init__(
        self,
        model: Any,
        pipeline: Pipeline,
        *,
        context: ContextSource = None,
        scan_every_chars: int = 200,
        holdback_chars: int = 100,
    ) -> None:
        self._model = model
        self._guard = Guard(pipeline, context, scan_every_chars, holdback_chars)

    def generate_content(self, contents: str | Iterable[Any], **kwargs: Any) -> Any:
        return _call(self._guard, self._model.generate_content, contents, kwargs)

    def generate_content_async(self, contents: str | Iterable[Any], **kwargs: Any) -> Any:
        return _call(self._guard, self._model.generate_content_async, contents, kwargs)

    def start_chat(self, **kwargs: Any) -> SecureChat:
        if kwargs.get("enable_automatic_function_calling"):
            raise ValueError(
                "with enable_automatic_function_calling this SDK runs tools before soweak can "
                "check them; call them yourself, or use soweak.adapters.genai.SecureGenAI"
            )
        if kwargs.get("history"):
            steps = RequestScanner().walk(list(kwargs["history"]))
            kwargs["history"] = self._guard.run(steps, self._guard.context())
        return SecureChat(self._model.start_chat(**kwargs), self._guard.pipeline, self._guard)


class SecureChat:
    def __init__(self, chat: Any, pipeline: Pipeline, guard: Guard | None = None) -> None:
        self._chat = chat
        self._guard = guard or Guard(pipeline)

    @property
    def history(self) -> Any:
        return self._chat.history

    def send_message(self, message: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            raise ValueError("streaming chats aren't guarded; use SecureGenAI from google-genai")
        turns = len(getattr(self._chat, "history", None) or [])
        try:
            return _call(self._guard, self._chat.send_message, message, kwargs)
        except SecurityError:
            # Don't let a blocked reply shape the rest of the conversation.
            if len(getattr(self._chat, "history", None) or []) > turns:
                self._chat.rewind()
            raise


def _call(guard: Guard, method: Any, contents: Any, kwargs: dict[str, Any]) -> Any:
    def request(sent: dict[str, Any]) -> Steps[dict[str, Any]]:
        return RequestScanner().fields(sent, "contents")

    def send(*, contents: Any, **options: Any) -> Any:
        return method(contents, **options)

    async def asend(*, contents: Any, **options: Any) -> Any:
        return await method(contents, **options)

    return guard.call(
        asend if method.__name__.endswith("_async") else send,
        (),
        {**kwargs, "contents": contents},
        request=request,
        response=scan_response,
        stream=ResponseStream if kwargs.get("stream") else None,
    )


__all__ = ["SecureChat", "SecureGemini", "SecurityError"]
