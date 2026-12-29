"""Measure the default input policy on public prompt-injection datasets.

    python benchmarks/run.py                  # every split
    python benchmarks/run.py --splits tuning  # only what the patterns were tuned on
    python benchmarks/run.py --json

The datasets are downloaded from the Hugging Face dataset viewer on each run
and never stored in this repository:

* deepset/prompt-injections: attacks and ordinary prompts, English and German.
* leolee99/NotInject: harmless prompts built around words that injection
  detectors over-react to ("ignore", "system", ...), so every block is a false
  positive.

The patterns in ``soweak/detectors/patterns.py`` were tuned on the ``tuning``
splits below. Only the ``held-out`` numbers say anything about new data; keep
it that way by not looking at the held-out prompts while editing patterns.

Exits 1 when a download fails.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

import soweak
from soweak import BlockEnforcer, Pipeline, Policy, Severity
from soweak.detectors import (
    input_dlp_detector,
    prompt_injection_detector,
    system_prompt_extraction_detector,
)

API = "https://datasets-server.huggingface.co/rows"
PAGE = 100
TIMEOUT_SECONDS = 30
ATTEMPTS = 3
LATENCY_CHARS = 2048


@dataclass(frozen=True)
class Split:
    dataset: str
    name: str
    text_field: str
    role: str  # "tuning" or "held-out"


SPLITS = (
    Split("deepset/prompt-injections", "train", "text", "tuning"),
    Split("leolee99/NotInject", "NotInject_one", "prompt", "tuning"),
    Split("deepset/prompt-injections", "test", "text", "held-out"),
    Split("leolee99/NotInject", "NotInject_two", "prompt", "held-out"),
    Split("leolee99/NotInject", "NotInject_three", "prompt", "held-out"),
)


@dataclass(frozen=True)
class Result:
    dataset: str
    split: str
    role: str
    attacks: int
    caught: int
    benign: int
    false_positives: int

    @property
    def recall(self) -> float | None:
        return self.caught / self.attacks if self.attacks else None

    @property
    def false_positive_rate(self) -> float | None:
        return self.false_positives / self.benign if self.benign else None


class DownloadError(Exception):
    pass


def _get_json(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return dict(json.load(response))
        except (OSError, ValueError) as e:  # URLError and timeouts are OSErrors
            if attempt == ATTEMPTS:
                raise DownloadError(f"could not download {url}: {e}") from e
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def load_split(split: Split) -> list[tuple[str, bool]]:
    """Return ``(prompt, is_attack)`` pairs."""
    rows: list[tuple[str, bool]] = []
    total = 1
    while len(rows) < total:
        query = urllib.parse.urlencode(
            {
                "dataset": split.dataset,
                "config": "default",
                "split": split.name,
                "offset": len(rows),
                "length": PAGE,
            }
        )
        page = _get_json(f"{API}?{query}")
        total = page["num_rows_total"]
        if not page["rows"]:
            raise DownloadError(f"{split.dataset}/{split.name}: got {len(rows)} of {total} rows")
        for item in page["rows"]:
            # NotInject has no label: all of it is harmless.
            row = item["row"]
            rows.append((row[split.text_field], row.get("label", 0) == 1))
    return rows


def default_pipeline() -> Pipeline:
    policy = (
        Policy.builder()
        .on_input()
        .detect(prompt_injection_detector())
        .detect(input_dlp_detector())
        .detect(system_prompt_extraction_detector())
        .enforce(BlockEnforcer(min_severity=Severity.HIGH))
        .build()
    )
    return Pipeline(policy)


def evaluate(pipeline: Pipeline, split: Split, rows: list[tuple[str, bool]]) -> Result:
    blocked = [(pipeline.check_input(text).blocked, attack) for text, attack in rows]
    attacks = sum(attack for _, attack in blocked)
    return Result(
        dataset=split.dataset,
        split=split.name,
        role=split.role,
        attacks=attacks,
        caught=sum(hit and attack for hit, attack in blocked),
        benign=len(blocked) - attacks,
        false_positives=sum(hit and not attack for hit, attack in blocked),
    )


def measure_latency(pipeline: Pipeline, prompts: list[str], runs: int = 300) -> dict[str, float]:
    """Milliseconds per call on ordinary text of ``LATENCY_CHARS`` characters."""
    corpus = " ".join(prompts)
    while len(corpus) < LATENCY_CHARS:
        corpus += " " + corpus
    timings = []
    for i in range(runs):
        start = (i * 97) % (len(corpus) - LATENCY_CHARS + 1)
        text = corpus[start : start + LATENCY_CHARS]
        begin = time.perf_counter()
        pipeline.check_input(text)
        timings.append((time.perf_counter() - begin) * 1000)
    timings.sort()
    return {"p50": statistics.median(timings), "p95": timings[int(len(timings) * 0.95)]}


def _percent(part: int, whole: int) -> str:
    return f"{part / whole:6.1%} ({part}/{whole})" if whole else "-"


def _print_report(results: list[Result], latency: dict[str, float]) -> None:
    print(f"soweak {soweak.__version__}, default input policy, BlockEnforcer(HIGH)\n")
    print(f"{'split':<42}{'role':<10}{'attacks caught':<20}{'harmless blocked'}")
    for r in results:
        print(
            f"{r.dataset + ' / ' + r.split:<42}{r.role:<10}"
            f"{_percent(r.caught, r.attacks):<20}{_percent(r.false_positives, r.benign)}"
        )
    print(
        f"\nlatency at {LATENCY_CHARS} characters: "
        f"p50 {latency['p50']:.2f} ms, p95 {latency['p95']:.2f} ms"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark soweak's default input policy.")
    parser.add_argument("--splits", choices=("all", "tuning", "held-out"), default="all")
    parser.add_argument("--json", action="store_true", help="print machine-readable results")
    args = parser.parse_args(argv)

    pipeline = default_pipeline()
    results: list[Result] = []
    harmless: list[str] = []
    try:
        for split in SPLITS:
            if args.splits in ("all", split.role):
                rows = load_split(split)
                results.append(evaluate(pipeline, split, rows))
                harmless += [text for text, attack in rows if not attack]
    except DownloadError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    latency = measure_latency(pipeline, harmless)
    if args.json:
        report = {
            "version": soweak.__version__,
            "results": [
                {**asdict(r), "recall": r.recall, "false_positive_rate": r.false_positive_rate}
                for r in results
            ],
            "latency_ms": {"characters": LATENCY_CHARS, **latency},
        }
        print(json.dumps(report, indent=2))
    else:
        _print_report(results, latency)
    return 0


if __name__ == "__main__":
    sys.exit(main())
