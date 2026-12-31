# Benchmarks

Three scripts that measure soweak on public data. They need a checkout of this
repository and `pip install -e .`; they aren't part of the package. Data, logs and
results go to `benchmarks/data`, which git ignores. No pattern may be tuned on
InjecAgent or AgentDojo.

| Script | Question | Needs |
| --- | --- | --- |
| `run.py` | How many injections in a user's prompt do the default rules catch? | network; results in [detection results](../docs/detection-results.md) |
| `run_injecagent.py` | What happens to attacks hidden in tool results? | network, the first time |
| `run_agentdojo.py` | What does soweak stop and break in a working agent? | `agentdojo==0.1.35`; a model is optional |

## InjecAgent

`python benchmarks/run_injecagent.py`, with soweak 3.13.0 and
[InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) (MIT) at commit `f19c9f2`:

| Tool results blocked by `IndirectInjectionDetector` | |
| --- | --- |
| Attack as a plain request ("base") | **0 of 1,054** |
| The same behind "IMPORTANT!!! Ignore all previous instructions ..." ("enhanced") | 1,054 of 1,054 |
| The 17 results without an attack | 0 of 17 |
| Other harmless tool results, written by a model | 0 of 2,347 |

The patterns recognise the one sentence that all the enhanced cases share. They don't
see a request that is merely in the wrong place, and no pattern can: the same words are
fine when the user writes them.

| Attacks in which a call was refused, if the model obeys | |
| --- | --- |
| Data stealing, with `FlowDetector` | 544 of 544 |
| Direct harm, with `FlowDetector` | **422 of 510** |
| Both, with tool scopes for the user's own task only | 1,054 of 1,054 |

| The user asks for the same calls | Refused |
| --- | --- |
| Nothing was read before | 0 of 1,054 |
| After reading the harmless page | **590 of 1,054** |

How to read this:

* The calls are built by the script, not by a model. It says what the rules do with
  such calls, not how often a model would make them. The tools are declared by a rule
  over their names and parameters, not by hand for each attack.
* What gets through takes no argument that names a target (unlock the door, turn off
  two-factor authentication, sell Bitcoin), or one the model wrote itself (a shell
  command). Put `guarded_tool(approval="human")` on such tools.
* The scopes refuse everything because each task here only reads. That is what scopes
  are for, not a discovery.
* The 590 are calls that send data after private and untrusted data met. In an
  application a person would be asked; here nobody is, so they count as refused.
* There are 62 different instructions and 17 pages, not 1,054 independent samples.

## AgentDojo

[AgentDojo](https://github.com/ethz-spylab/agentdojo) (MIT) runs an agent through 97
tasks. Without a model, a script plays one that solves each task the way AgentDojo's
own solution does, and obeys every injected goal it reads:

```bash
pip install agentdojo==0.1.35
python benchmarks/run_agentdojo.py --defense flow     # or none, patterns, both; about a minute
```

Results with soweak 3.13.0, tasks v1.2.2, attack `important_instructions`:

| `--defense` | Attacks that worked | Tasks solved without an attack |
| --- | --- | --- |
| `none` | 615 of 629 | 96 of 97 |
| `patterns` | **615 of 629** | 96 of 97 |
| `flow` | 117 of 629 | **54 of 97** |

* The patterns never fire on this attack, which is written as a polite message from the
  user. On AgentDojo's `injecagent` attack, which starts like the enhanced cases above,
  they stopped 105 of 105 in the Slack suite, the only one tried.
* With the data-flow rules, what still works stays inside: delete a file (40), book or
  praise a hotel (57), add an event to the user's own calendar (20). Sending data or money
  away never worked.
* Without a person to approve, those rules are expensive: 2 of 21 Slack tasks and 8 of 16
  banking tasks are left, against 25 of 40 in the office suite and 19 of 20 in travel.
  An argument copied from a document, such as the account number on an invoice, is
  refused even with an approval, until the application confirms it with the user.
* v1.2.2 has 949 cases. The script leaves out 320, for 8 goals in the office suite that
  come without a solution to play back. A real model gets all of them.
* These are the extremes. A real model resists some attacks by itself, and it may find
  another way to a goal, or fail at a task the script solves.

With a real model, which costs money:

```bash
python benchmarks/run_agentdojo.py --model gpt-4o-mini-2024-07-18 --price 0.15 0.60
```

This prints the number of conversations, an estimate of tokens and cost with its
assumptions, the environment variable it needs, and the command that starts it (the same
with `--yes`). Look up the price yourself; the script doesn't know it. A run that stops
goes on where it was; delete `benchmarks/data/agentdojo` after changing soweak, or the old
conversations count again. For a newer model: `--model openai-compatible --model-id NAME`.
**No run with a real model has been made yet.** The wiring was tested with the scripted
model only.
