# Testing a guarded application with red-team tools

Three red-team tools, pointed at the same small application: a model behind
soweak, in [`guarded_app.py`](guarded_app.py). Its model is a stand-in that repeats
the prompt, so everything here runs without a key. It is also the worst case: a
model that says whatever it is asked to say. Replace `model` and `pipeline` with
yours before you draw conclusions about your application.

| Tool | Version tested | What the example shows |
| --- | --- | --- |
| [garak](garak/README.md) | 0.18.0 | a function as the target of its probes |
| [PyRIT](pyrit/README.md) | 1.3.0 | a `PromptTarget`, attacked and scored |
| [promptfoo](promptfoo/README.md) | 0.128.0 | a Python provider that reports blocks, with assertions for CI |

Install each tool in its own environment: they pin many packages. Nothing in this
folder is part of the soweak package.
