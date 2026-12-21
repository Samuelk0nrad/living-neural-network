"""Apply the predeclared two-reference decision to the joint motion experiments."""

import argparse
import json
import re
from itertools import product
from pathlib import Path

import numpy as np

from .. import (
    file_trials,
    latency_selection,
    refinement_choice,
    selection,
    transfer_results,
)
from . import choice, motion, screen, trust

OUTPUT = trust.FOLDER / "motion.md"
TIMES = motion.SOURCE.with_name("motion-times.json")
NAMES = {
    "original": "Original",
    "attention": "Attention",
    "signed": "Signed",
    "wide": "Wide",
    "wide-attention": "Wide attention",
    "wide-signed": "Wide signed",
    "long-original": "Long visits, original",
    "long-attention-8": "Long visits, attention 8",
    "long-signed-8": "Long visits, signed 8",
    "long-attention-32": "Long visits, attention 32",
    "long-signed-32": "Long visits, signed 32",
    **{k: choice.NAMES[k] for k in trust.REFERENCE},
}
CONTRASTS = (
    ("attention", "original"),
    ("signed", "original"),
    ("signed", "attention"),
    ("wide", "original"),
    ("wide-attention", "wide"),
    ("wide-signed", "wide"),
    ("wide-signed", "wide-attention"),
    ("wide-attention", "attention"),
    ("wide-signed", "signed"),
    ("long-original", "original"),
    ("long-attention-8", "attention"),
    ("long-signed-8", "signed"),
    ("long-attention-32", "long-attention-8"),
    ("long-signed-32", "long-signed-8"),
    ("long-attention-32", "long-original"),
    ("long-signed-32", "long-original"),
    ("long-signed-32", "long-attention-32"),
)


def validate(raw, folder=None):
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(motion.settings())).items()) or [
        (r["case"], r["init"]) for r in raw["runs"]
    ] != list(product(motion.CASES, selection.INITS)):
        raise ValueError("Unexpected motion experiment or missing pair")
    refs = json.loads((file_trials.FOLDER / "data/capacity.json").read_text())["runs"]
    original = {(r["case"], r["init"]): r for r in refs}
    seen = set()
    for r in raw["runs"]:
        k, i = r["case"], r["init"]
        digest = r["sha256"]
        if not re.fullmatch("[0-9a-f]{64}", digest) or digest in seen:
            raise ValueError("Invalid or repeated checkpoint digest")
        seen.add(digest)
        if r["updates"] != motion.UPDATES or r["parameters"] != motion.COUNTS[motion.CASES[k][1]]:
            raise ValueError("Unexpected training budget")
        if k in motion.REFERENCE:
            ref = original[motion.REFERENCE[k], i]
            if any(r[field] != ref[field] for field in ("trials", "delayed", "goals", "moving")):
                raise ValueError("Original and wide must reproduce the archived outcomes")
        if folder is not None:
            path = motion.checkpoint(folder, k, i)
            if file_trials.fingerprint(path) != digest:
                raise ValueError("Weights changed")
            if k in motion.REFERENCE:
                motion.verify(i, k, motion.load(path, k), r)


def summarize(raw, folder=None):
    validate(raw, folder)
    values = choice.measurements(raw["runs"], motion.CASES, latency_selection.seeds)
    fixed = choice.summarize(json.loads(screen.SOURCE.read_text()))[0]
    values.update({k: fixed[k] for k in trust.REFERENCE})
    if any(not np.array_equal(a, values["fixed8"][k]) for k, a in values["original"].items()):
        raise ValueError("Fixed reference changed")
    rows = {
        k: {ref: choice.compare(values, k, ref) for ref in trust.REFERENCE} for k in motion.CASES if k != "original"
    }
    return values, rows, choice.choose(rows)


def timings(raw, folder):
    return [
        {
            "case": r["case"],
            "init": r["init"],
            "sha256": r["sha256"],
            **json.loads(motion.checkpoint(folder, r["case"], r["init"]).with_suffix(".times.json").read_text()),
        }
        for r in raw["runs"]
    ]


def costs(raw, times):
    if any(
        any(c[k] != r[k] for k in ("case", "init", "sha256"))
        or not 0 < c["training_cpu_s"] < np.inf
        or not 0 < c["assessment_cpu_s"] < np.inf
        for r, c in zip(raw["runs"], times, strict=True)
    ):
        raise ValueError("Invalid or unpaired training times")
    return {k: [c["training_cpu_s"] for c in times if c["case"] == k] for k in motion.CASES}


def table(fields):
    return "| " + " | ".join(fields) + " |"


def report(raw, times):
    values, rows, candidate = summarize(raw)
    seconds = costs(raw, times)
    lines = [
        "# Can the motion predictor learn from earlier commands?",
        "",
        f"**Nominate {NAMES[candidate]} for fresh testing.**"
        if candidate
        else "**Keep the existing controllers.** No new motion model passed both development comparisons.",
        "The [rule and architecture](motion-protocol.md) were fixed at `a96d59c`.",
        "These are six reused development fits per setting. The two references",
        "reproduced the twelve earlier original and wide networks weight for",
        "weight, and every [archived visit](../round-6/refinements.md) matched.",
        "",
        "## What changed when the model controlled a body?",
        "",
        "The ordinary and 40 ms columns show mean reward. Higher is better.",
        "Each mean gives equal weight to seven bodies on four paired starts per",
        "fit. Other columns show the benefit of correct goal feedback on the ring,",
        "reward after a goal reversal and reward with a moving goal. Failures count",
        "all ordinary planar crashes, cart falls and quad crashes over 24 visits",
        "per body. A single visit can include multiple restarts.",
        "",
        "| Predictor | Ordinary | 40 ms | Ring benefit | Reversal | Moving | Failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for k in ("adaptive", *motion.CASES):
        v = values[k]
        lines.append(
            table(
                [
                    NAMES[k],
                    *[f"{v[n].mean():+.5f}" for n in ("main", "delayed", "feedback", "reversal", "moving")],
                    " / ".join(map(str, v["trials_failures"])),
                ]
            )
        )
    lines += [
        "",
        "## Which part made a difference?",
        "",
        "Each comparison subtracts the second model from the first using",
        "the same six training seeds. Wins count positive paired changes for",
        "ordinary and delayed motors respectively. Increasing the visit length",
        "changes the data. Only the 32 versus 8 comparisons on the same long",
        "visits isolate the effect of reading more history. All predictors",
        "still plan two commands ahead and use eight outcomes for reward.",
        "Adaptive uses the original weights with its existing feedback rule.",
        "",
        "| Model | Compared with | Ordinary | 40 ms | Wins |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for k, ref in CONTRASTS:
        d = choice.compare(values, k, ref)
        lines.append(
            table(
                [NAMES[k], NAMES[ref], f"{d['ordinary']:+.5f}", f"{d['delayed']:+.5f}", f"{d['first']} / {d['second']}"]
            )
        )
    for ref in trust.REFERENCE:
        lines += [
            "",
            f"## Selection against {NAMES[ref]}",
            "",
            "Minimum is the worst combined change when omitting any one body.",
            "A loss means that at least five of six fits and the mean got worse",
            "on an ordinary body or goal check. Negative failure changes are better.",
            "",
            "| Predictor | Ordinary | 40 ms | Wins | Minimum | Failure changes | With delay | Losses |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for k, both in rows.items():
            d = both[ref]
            lines.append(
                table(
                    [
                        NAMES[k],
                        f"{d['ordinary']:+.5f}",
                        f"{d['delayed']:+.5f}",
                        f"{d['first']} / {d['second']}",
                        f"{d['minimum']:+.5f}",
                        refinement_choice.failures(d["failures"]),
                        refinement_choice.failures(d["delayed_failures"]),
                        ", ".join(transfer_results.NAMES.get(name, name) for name in d["losses"]) or "None",
                    ]
                )
            )
    for field, title in (("", "Ordinary motors"), ("delayed_", "40 ms delay")):
        lines += [
            "",
            f"## {title} on individual bodies",
            "",
            "Each cell shows the change in mean reward from Adaptive 8/16.",
            "",
            table(["Predictor", *[transfer_results.NAMES[b] for b in screen.trials.BODIES]]),
            table(["---", *(["---:"] * len(screen.trials.BODIES))]),
        ]
        for k in motion.CASES:
            lines.append(
                table(
                    [
                        NAMES[k],
                        *[
                            f"{(values[k][field + b] - values['adaptive'][field + b]).mean():+.4f}"
                            for b in screen.trials.BODIES
                        ],
                    ]
                )
            )
    lines += [
        "",
        "## How much work did each model need?",
        "",
        "Every fit used 229,376 simulated commands including forks, 32,768",
        "branch pairs and 8,192 parameter updates. CPU seconds span generation,",
        "training, checkpoint writing and reloading. The median and range cover",
        "six single-threaded jobs running alongside other jobs on this machine.",
        "These are descriptive times. Updates and data budgets are matched,",
        "but the number of arithmetic operations differs.",
        "",
        "| Predictor | Weights | Commands per visit | History | Median CPU s | Range |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, (length, width, history, _, _) in motion.CASES.items():
        s = seconds[k]
        lines.append(
            table(
                [
                    NAMES[k],
                    f"{motion.COUNTS[width]:,}",
                    str(length),
                    str(history),
                    f"{np.median(s):.1f}",
                    f"{min(s):.1f}–{max(s):.1f}",
                ]
            )
        )
    lines += [
        "",
        "[Saved visits](data/motion.json) · [Timings](data/motion-times.json) ·",
        "[Motion predictor](../../lab/continual/attention/retrieval.py) ·",
        "[Training](../../lab/continual/attention/motion.py) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path, help="Verify all checkpoints in this directory")
    parser.add_argument("--record-times", type=Path, help="Collect per-fit CPU records once")
    args = parser.parse_args()
    saved = json.loads(motion.SOURCE.read_text())
    if args.check and args.record_times:
        parser.error("Choose either --record-times or --check")
    if args.record_times:
        validate(saved, args.record_times)
        TIMES.write_text(json.dumps(timings(saved, args.record_times), allow_nan=False, indent=2) + "\n")
    if args.verify:
        validate(saved, args.verify)
    content = report(saved, json.loads(TIMES.read_text()))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the joint motion report")
    else:
        OUTPUT.write_text(content)
    print(summarize(saved)[-1])
