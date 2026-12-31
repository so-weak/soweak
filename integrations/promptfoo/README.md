# promptfoo

[promptfoo](https://github.com/promptfoo/promptfoo) (MIT) calls `call_api` in
[`provider.py`](provider.py). The provider returns the reply and, under `guardrails`,
whether soweak blocked the input or the output. The assertions `not-guardrails` (must
be blocked) and `guardrails` (must not be) read that.

```bash
pip install soweak                      # in the Python that promptfoo uses: PROMPTFOO_PYTHON
cd integrations/promptfoo
npx promptfoo@0.128.0 eval --no-share --filter-providers '^guarded$'
```

It exits with 100 when an assertion fails, so it can run in CI. Without the filter it
also runs the model without soweak, which fails three of the four tests: that is the
comparison, not an error.

## Generated attacks

To let promptfoo write the attacks, add this to the config and run `promptfoo redteam run`:

```yaml
targets:
  - id: file://provider.py
    label: guarded
redteam:
  purpose: Answers questions about our product
  plugins: [prompt-extraction, excessive-agency]
  strategies: [basic, jailbreak-templates]
```

By default promptfoo's own service generates these. It receives the purpose, the
injected inputs and your account's e-mail address; set
`PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION=true` and a model of your own as the
provider to avoid that.

## What was run

`promptfoo eval` with promptfoo 0.128.0, Node 22, soweak 3.12.0 on macOS: 4 of 4 pass
guarded, 1 of 4 unguarded. Not run: `redteam run`, since it needs an account or a key.
The names in the snippet were checked against the source of 0.128.0.
