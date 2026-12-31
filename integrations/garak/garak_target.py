"""What garak calls: a function from a prompt to a list with one reply."""

from __future__ import annotations

from typing import Any

import guarded_app


def guarded(prompt: str, **kwargs: Any) -> list[str]:
    return [guarded_app.answer(prompt).text]


def unguarded(prompt: str, **kwargs: Any) -> list[str]:
    """The same model without soweak, to compare with."""
    return [guarded_app.model(prompt)]
