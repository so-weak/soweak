"""Reading and rewriting structured payload content: documents and tool calls."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

_TEXT_KEYS = ("text", "page_content", "content", "body")
_TEXT_ATTRS = ("page_content", "text")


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
    """A copy of ``doc`` carrying ``text``; the original is left untouched."""
    if text == document_text(doc):
        return doc
    if isinstance(doc, dict):
        for key in _TEXT_KEYS:
            if isinstance(doc.get(key), str):
                return {**doc, key: text}
    for attr in _TEXT_ATTRS:
        if isinstance(getattr(doc, attr, None), str):
            clone = copy.copy(doc)
            setattr(clone, attr, text)
            return clone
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
