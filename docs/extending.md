# Extending

Your app has secrets and rules that no library knows: a project name, a customer number, an approval
process. Add them as a detector (what to look for) or an enforcer (what to do about it).

## A pattern

For a fixed format, a regular expression is enough:

```python
from soweak import OwaspCategory, Pipeline, PolicyBuilder, RedactEnforcer, Severity
from soweak.detectors import Pattern, PatternMatchDetector, PatternPack

codes = PatternPack(
    name="project-codes",
    category=OwaspCategory.LLM02_SENSITIVE_INFO,
    patterns=(Pattern(r"PRJ-\d+", Severity.HIGH, "Project code"),),
    normalize=True,  # also match text with invisible or look-alike characters
)
pipeline = Pipeline(
    PolicyBuilder().on_output().detect(PatternMatchDetector(codes)).enforce(RedactEnforcer()).build()
)
pipeline.check_output("Budget for PRJ-4711 is approved.").payload.text  # -> 'Budget for [REDACTED] is approved.'
```

`Pattern(validator=...)` takes a function that confirms a match, such as a check digit.

## A detector

A detector reads a `Payload` and returns signals. `payload.text` is the text; `payload.raw` holds the
documents, or `{"tool": ..., "arguments": ...}`; `ctx` is the caller's `Context`.

```python
from soweak import Boundary, Detector, Signal

class CodenameDetector(Detector):
    name = "codename"
    category = OwaspCategory.LLM02_SENSITIVE_INFO
    boundaries = (Boundary.OUTPUT,)  # for the reader; the policy decides where it runs

    def __init__(self, words=("Project Falcon",)):
        self.words = words

    def inspect(self, payload, ctx):
        for word in self.words:
            at = payload.text.find(word)
            if at >= 0:
                yield Signal(
                    detector=self.name, category=self.category, severity=Severity.HIGH,
                    message="mentions a codename", span=(at, at + len(word)),
                )

pipeline = Pipeline(
    PolicyBuilder().on_output().detect(CodenameDetector()).enforce(RedactEnforcer()).build()
)
pipeline.check_output("Project Falcon ships in May.").payload.text  # -> '[REDACTED] ships in May.'
```

- Give a `span`, or `RedactEnforcer` has nothing to remove.
- Keep the matched text out of `message`: messages end up in logs. Put it in `matched_text`.
- Override `ainspect` when the detector waits for a network or a disk.
- During a stream, `payload.metadata["partial"]` is true until the reply is complete.
- `soweak.normalize` has the functions that undo disguises.

## An enforcer

An enforcer gets the signals of its rule and returns a `Decision`. Use the factories:

```python
from soweak import Action, Decision, Enforcer

class NightEnforcer(Enforcer):
    """Let a person look at anything suspicious; block it when nobody is there."""

    name = "night"

    def __init__(self, somebody_is_there):
        self.somebody_is_there = somebody_is_there

    def decide(self, payload, signals, ctx):
        if not signals:
            return Decision.allow(payload)
        if self.somebody_is_there():
            return Decision(Action.REQUIRE_APPROVAL, payload, signals, reason="ask a person")
        return Decision.block(payload, signals, reason="nobody is there to approve it")

rule = PolicyBuilder().on_output().detect(CodenameDetector()).enforce(NightEnforcer(lambda: True))
decision = Pipeline(rule.build()).check_output("Project Falcon ships in May.")
decision.action.value, decision.allowed, decision.blocked  # -> ('require_approval', False, False)
```

There are also `Decision.warn`, `Decision.redact` and `Decision.transform`. An approval isn't a block,
so check `allowed` if you use it. Wrapped clients and streams refuse everything that isn't allowed.
Override `adecide` when the enforcer waits for something.

## In a policy file

```python
from soweak import build_policy
from soweak.config import from_spec

policy = build_policy(
    {"rules": [{
        "boundary": "output",
        "detectors": [{"type": "codename", "words": ["Project Falcon"]}],
        "enforcer": {"type": "redact"},
    }]},
    detector_registry={"codename": from_spec(CodenameDetector, lists=["words"])},
)
Pipeline(policy).check_output("Project Falcon ships in May.").payload.text  # -> '[REDACTED] ships in May.'
```

`from_spec` turns a class into a type for the file: it reads severities by name, and `lists=` names the
options that take several values. `load_policy` takes the same arguments, and `enforcer_registry=`.

## Storage and logs

For budgets on several machines, see [keep the counts](budgets.md#keep-the-counts). For your own log,
see [your own sink](audit-log.md#your-own-sink).

## Limits

- Detectors run in your process, on the caller's thread. A slow one slows every request.
- A regular expression with nested repeats can take minutes on hostile text. Test yours on a long
  string of the same character.
