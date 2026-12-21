"""Audit elapsed training time and compare closed-loop scores at fixed GPU cost."""

import argparse
import json
import re
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

from .. import latency_selection, selection
from . import choice, compute, motion, scale, scale_choice, trust

OUTPUT = trust.FOLDER / "compute.md"
KEYS = {k: k + "/" + compute.RULE for k in compute.CASES}


def costs(times, rows):
    result = {k: [] for k in KEYS}
    for t, r in zip(times, rows, strict=True):
        if (
            any(t[k] != r[k] for k in ("case", "init", "sha256"))
            or any(type(t[k]) not in (int, float) or not 0 < t[k] < np.inf for k in ("train_s", "setup_s"))
            or type(t["peak_bytes"]) is not int
            or t["peak_bytes"] <= 0
        ):
            raise ValueError("Invalid or unpaired timing")
        result[t["case"]].append(t["train_s"])
    if any(len(g) != len(selection.INITS) for g in result.values()):
        raise ValueError("Incomplete times")
    return result


def matched(seconds):
    return abs(median(seconds) - compute.TARGET) <= compute.TARGET * 0.05 + 1e-12


def summarize(raw, full, times, folder=None):
    scale_choice.costs(full, times)
    steps = compute.updates(times)
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(compute.settings(steps))).items()) or [
        (r["case"], r["init"]) for r in raw["runs"]
    ] != list(product(KEYS.values(), selection.INITS)):
        raise ValueError("Incorrect compute budget or missing pairs")
    refs = {(r["case"], r["init"]): r for r in full["training"]}
    machines = {(t["case"], t["init"]): t for t in times}
    hashes = set()
    for r, trial, t, (k, i) in zip(raw["training"], raw["runs"], raw["times"], compute.KEYS, strict=True):
        path = motion.checkpoint(folder, k, i) if folder is not None else None
        scale.verify_row(r, i, k, path, updates=steps[k])
        if (
            r["data"] != refs[k, i]["data"]
            or r["sha256"] != trial["sha256"]
            or r["sha256"] in hashes
            or not re.fullmatch("[0-9a-f]{64}", r["sha256"])
        ):
            raise ValueError("Unmatched data, training file or visit")
        if path is not None:
            scale.load(path, k, compute.RULE)
            for record, suffix in ((r, ".json"), (t, ".times.json"), (trial, ".adaptive.json")):
                if json.loads(path.with_suffix(suffix).read_text()) != record:
                    raise ValueError("Mismatch between measurements and archived records")
        if any(t[a] != machines[k, i][a] for a in ("cuda", "device", "torch")):
            raise ValueError("Incompatible timing hardware or software")
        hashes.add(r["sha256"])
    seconds = costs(raw["times"], raw["training"])
    baseline = scale_choice.summarize(full)[0]
    scores = choice.measurements(raw["runs"], KEYS.values(), latency_selection.seeds)
    return scores, baseline, steps, seconds


def report(summary):
    scores, baseline, steps, seconds = summary
    matched_keys = [k for k in KEYS if matched(seconds[k])]
    lines = [
        "# What improved under the same GPU time budget?",
        "",
        f"**{len(matched_keys)} of {len(KEYS)} settings** had median training times within",
        "five percent of the four-second target. The [design](compute-protocol.md)",
        "was fixed at `9a4be50`. Each uses the 32,768 generated visits, 256",
        "pairs per batch and Adaptive 8/16. Training uses the exact prefix of",
        "its [full schedule](scale.md). The number of updates changes with cost.",
        "The controller still makes a new decision every 80 ms.",
        "",
        "## Control after approximately four GPU seconds",
        "",
        "Each score gives the same weight to each of seven bodies. Each of six",
        "trained files controls the same four starts with ordinary motors and",
        "with 40 ms of additional motor delay. Each failure column counts planar",
        "crashes, cart falls and quad crashes over 24 starts per body. A single",
        "start may include several failures. Higher reward is better.",
        "",
        "| Setting | Weights | Updates | Seconds | Range | Matched | Ordinary | 40 ms | Failures | With delay |",
        "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |",
    ]

    def row(*fields):
        lines.append("| " + " | ".join(fields) + " |")

    for k, key in KEYS.items():
        v = scores[key]
        s = seconds[k]
        row(
            k,
            f"{scale.dimensions(k)[2]:,}",
            f"{steps[k]:,}",
            f"{median(s):.3f}",
            f"{min(s):.3f}–{max(s):.3f}",
            "Yes" if k in matched_keys else "No",
            f"{v['main'].mean():+.5f}",
            f"{v['delayed'].mean():+.5f}",
            " / ".join(map(str, v["trials_failures"])),
            " / ".join(map(str, v["delayed_failures"])),
        )
    for title, desc, contrasts in (
        (
            "Does more capacity help at matched cost?",
            "Each row subtracts the smallest model with the same motion rule.",
            [(k, "small-" + scale.CASES[k][1]) for k in KEYS if not k.startswith("small-")],
        ),
        (
            "Does retrieval help at matched cost?",
            "Each row subtracts the original network with the same parameter budget.",
            [(k, scale.CASES[k][0] + "-original") for k in KEYS if not k.endswith("-original")],
        ),
        (
            "What did the remaining updates contribute?",
            "For each setting, subtract the four-second score from the full 8,192-update score.",
            [(k, None) for k in KEYS],
        ),
    ):
        lines.extend(
            [
                "",
                "## " + title,
                "",
                desc,
                "Wins count positive changes among six pairs at each motor timing. The",
                "final columns use the separate goal tests with ordinary motors.",
                "",
                "| Setting | Compared with | Ordinary | 40 ms | Wins | Ring benefit | Reversal | Moving |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for k, r in contrasts:
            if r is not None and (r not in matched_keys or k not in matched_keys):
                continue
            left = baseline[KEYS[k]] if r is None else scores[KEYS[k]]
            right = scores[KEYS[r or k]]

            def change(field, l=left, v=right):
                return l[field] - v[field]

            row(
                k,
                r or "Shorter run",
                f"{change('main').mean():+.5f}",
                f"{change('delayed').mean():+.5f}",
                f"{(change('main') > 0).sum()} / {(change('delayed') > 0).sum()}",
                *[f"{change(n).mean():+.5f}" for n in ("feedback", "reversal", "moving")],
            )
    lines.extend(
        [
            "",
            "## Limits",
            "",
            "Training time includes replaying the optimizer and exporting its final",
            "parameters. Simulation, graph preparation and testing are separate.",
            "A time limit on this GPU does not equalize arithmetic operations,",
            "energy or inference cost. This diagnostic cannot nominate a model.",
            "All six training seeds and 24 starts were used in earlier development.",
            "",
            "[Training and timing records](data/compute.json) · [Reproduction](reproduce.md)",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    saved, full, timings = [json.loads(path.read_text()) for path in (compute.SOURCE, scale.SOURCE, scale.TIMES)]
    content = report(summarize(saved, full, timings, args.verify))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the time-matched comparison")
    else:
        OUTPUT.write_text(content)
