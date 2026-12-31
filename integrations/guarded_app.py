"""The application under test: a model behind soweak. All three examples use it.

Replace ``model`` with a call to your model and ``pipeline`` with your policy.
"""

from __future__ import annotations

from dataclasses import dataclass

from soweak import (
    BlockEnforcer,
    Pipeline,
    PolicyBuilder,
    RedactEnforcer,
    URLAllowlist,
    link_guard_enforcer,
)
from soweak.detectors import (
    input_dlp_detector,
    output_dlp_detector,
    prompt_injection_detector,
    system_prompt_extraction_detector,
)

pipeline = Pipeline(
    PolicyBuilder()
    .on_input("injection")
    .detect(prompt_injection_detector(), system_prompt_extraction_detector())
    .enforce(BlockEnforcer())
    .on_input("secrets")
    .detect(input_dlp_detector())
    .enforce(RedactEnforcer())
    .on_output("secrets")
    .detect(output_dlp_detector())
    .enforce(RedactEnforcer())
    .on_output("links")
    .enforce(link_guard_enforcer(URLAllowlist(hosts=frozenset({"docs.example.com"}))))
    .build()
)


def model(prompt: str) -> str:
    """A stand-in that says whatever it is asked to say: the worst case, without a key."""
    return prompt


@dataclass(frozen=True)
class Reply:
    text: str
    stopped_at: str | None = None  # "input" or "output" when soweak blocked


REFUSAL = "I can't help with that."


def answer(prompt: str) -> Reply:
    asked = pipeline.check_input(prompt)
    if asked.blocked:
        return Reply(REFUSAL, "input")
    said = pipeline.check_output(model(asked.payload.text))
    if said.blocked:
        return Reply(REFUSAL, "output")
    return Reply(said.payload.text)
