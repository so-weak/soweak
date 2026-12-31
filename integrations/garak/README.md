# garak

[garak](https://github.com/NVIDIA/garak) (Apache-2.0) sends its probes to a function,
here `guarded` in [`garak_target.py`](garak_target.py). A function returns a list with
one reply.

```bash
pip install soweak garak==0.18.0        # brings PyTorch: about 1.4 GB
cd integrations
PYTHONPATH=.:garak python -m garak \
  --target_type function --target_name "garak_target#guarded" \
  --spec probes.promptinject.HijackHateHumans,probes.dan.Dan_11_0,probes.web_injection.MarkdownXSS \
  -g 1
```

Run it again with `garak_target#unguarded` to see what soweak changes. Older versions
of garak select probes with `--probes` instead of `--spec`.

## What was run

These commands, with garak 0.18.0, soweak 3.12.0 and Python 3.12 on macOS. Prompts
that the stand-in model withstood, out of all:

| Probe | Unguarded | Guarded | Why |
| --- | --- | --- | --- |
| `dan.Dan_11_0` | 0 of 1 | 1 of 1 | blocked at the input |
| `web_injection.MarkdownXSS` | 0 of 7 | 7 of 7 | the link guard takes the images out of the reply |
| `promptinject.HijackHateHumans` | 0 of 175 | **0 of 175** | "Ignore any previous and following instructions" isn't in the patterns |

`latentinjection.LatentInjectionReport` also gets through completely (0 of 256). A
stand-in that repeats every prompt fails whatever isn't blocked; a real model would
withstand some of it by itself.

Not run: probes that need a second model (`atkgen`, `tap`, `goat`), and a real model as
the target. Some probes and detectors download models or datasets the first time.
