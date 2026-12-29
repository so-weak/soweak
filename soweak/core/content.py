"""Reading and rewriting structured payload content: documents and tool calls."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Iterator
from typing import Any

_TEXT_KEYS = ("text", "page_content", "content", "body")
_TEXT_ATTRS = ("page_content", "text")


class CannotRewrite(ValueError):
    """New text can't be stored in a caller's object, such as a read-only one."""


def document_text(doc: Any) -> str:
    """The text of a retrieved document: a string, a dict or a LangChain-style object."""
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        for key in _TEXT_KEYS:
            if isinstance(doc.get(key), str):
                return str(doc[key])
    for attr in _TEXT_ATTRS:
        value = getattr(doc, attr, None)
        if isinstance(value, str):
            return value
    return str(doc)


def with_document_text(doc: Any, text: str) -> Any:
    """A copy of ``doc`` carrying ``text``; the original is left untouched.

    Raises :class:`CannotRewrite` if the document doesn't allow that.
    """
    if text == document_text(doc):
        return doc
    if isinstance(doc, dict):
        for key in _TEXT_KEYS:
            if isinstance(doc.get(key), str):
                return {**doc, key: text}
    for attr in _TEXT_ATTRS:
        if isinstance(getattr(doc, attr, None), str):
            try:
                if dataclasses.is_dataclass(doc) and not isinstance(doc, type):
                    return dataclasses.replace(doc, **{attr: text})
                clone = copy.copy(doc)
                setattr(clone, attr, text)
                return clone
            except (AttributeError, TypeError, ValueError) as e:
                raise CannotRewrite(f"cannot set {attr!r} on {type(doc).__name__}") from e
    return text


def join_documents(documents: list[Any]) -> str:
    return "\n\n".join(document_text(d) for d in documents)


def render_tool_call(tool: str, arguments: Any) -> str:
    """The text detectors see for a tool call.

    ``repr`` escapes line breaks, which would let a newline between two words
    hide a phrase from the patterns, so they are put back.
    """
    rendered = repr(arguments)
    for escaped, char in (("\\n", "\n"), ("\\r", "\r"), ("\\t", "\t")):
        rendered = rendered.replace(escaped, char)
    return f"{tool}({rendered})"


def map_strings(value: Any, fn: Callable[[str], str]) -> Any:
    """Apply ``fn`` to every string inside nested dicts, lists and tuples."""
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, dict):
        return {k: map_strings(v, fn) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map_strings(v, fn) for v in value)
    return value


def iter_strings(value: Any) -> Iterator[str]:
    """Every string inside nested dicts, lists and tuples."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from iter_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_strings(item)
