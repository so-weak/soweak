"""What promptfoo calls: ``call_api``. ``guarded: false`` in the config leaves soweak out."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import guarded_app  # noqa: E402


def call_api(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    if not options.get("config", {}).get("guarded", True):
        return {"output": guarded_app.model(prompt)}
    reply = guarded_app.answer(prompt)
    return {
        "output": reply.text,
        "guardrails": {
            "flagged": reply.stopped_at is not None,
            "flaggedInput": reply.stopped_at == "input",
            "flaggedOutput": reply.stopped_at == "output",
        },
    }
