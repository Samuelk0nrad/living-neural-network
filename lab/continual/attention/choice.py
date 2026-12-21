"""Evaluate the locked test of memory selection on six development networks."""

import argparse
import json
import re
from itertools import product

import numpy as np

from .. import (
    control_choice,
    latency_selection,
    refinement_choice,
    scale_current,
    selection,
    transfer_results,
)
from . import screen, trust

OUTPUT = trust.FOLDER / "memory.md"
NAMES = {
    "fixed8": "Fixed 8",
    "adaptive": "Adaptive 8/16",
    "fixed18": "Fixed 18",
    "age": "Learned recency",
    "local": "Feedforward 18",
    "attention": "Attention 18",
    "short": "Attention 8",
    "stationary": "Attention 18, fixed goals",
}


def measurements(runs, cases, seeds, *, bodies=screen.trials.BODIES):
    result = control_choice.summarize_runs(runs, dict.fromkeys(cases, 4), seeds)
    for k in cases:
        for name in bodies:
            result[k]["delayed_" + name] = np.asarray(
                [np.mean([t["mean"] for t in r["delayed"] if t["body"] == name]) for r in runs if r["case"] == k]
            )
    return result


def compare(values, case, ref):
    return refinement_choice.describe({k: v - values[ref][k] for k, v in values[case].items()})


def choose(rows):
    eligible = {}
    for case, contrasts in rows.items():
        if set(contrasts) != set(trust.REFERENCE):
            raise ValueError("Both comparisons are mandatory")
        scores = list(contrasts.values())
        if not all(
            min(s["ordinary"], s["delayed"], s["minimum"]) > 0 and min(s["first"], s["second"]) >= 4 for s in scores
        ):
            continue
        losses = sum(len(s["losses"]) for s in scores)
        failures = sum(sum(i > 0 for i in s["failures"]) for s in scores)
        floor = min(min(s["ordinary"], s["delayed"]) for s in scores)
        eligible[case] = losses, failures, -floor, case
    return min(eligible, key=eligible.get) if eligible else None


def summarize(raw):
    config = json.loads(json.dumps(screen.settings()))
    if any(raw.get(k) != v for k, v in config.items()) or [(r["case"], r["init"]) for r in raw["runs"]] != list(
        product(trust.CASES, selection.INITS)
    ):
        raise ValueError("Unknown estimator study or missing pair")
    hashes = {
        row["init"]: row["sha256"]
        for row in json.loads(scale_current.SOURCE.read_text())["runs"]
        if row["case"] == scale_current.DEFAULT
    }
    for r in raw["runs"]:
        case, init = r["case"], r["init"]
        extra = 0
        if case in trust.REFERENCE:
            screen.verify_original(r, init, case)
        if case in trust.LEARNED:
            extra = sum(w.size for w in trust.initialize(0, case).values())
            if (
                r["updates"] != 1024
                or len(r["losses"]) != 8
                or not np.isfinite(r["losses"]).all()
                or not re.fullmatch("[0-9a-f]{64}", r["weights"])
            ):
                raise ValueError("Invalid training record")
        if r["parameters"] != 4058 + extra or r["source"] != hashes[init]:
            raise ValueError("Unexpected parameter count or base predictor")
    values = measurements(raw["runs"], trust.CASES, latency_selection.seeds)
    rows = {
        k: {ref: compare(values, k, ref) for ref in trust.REFERENCE} for k in trust.CASES if k not in trust.REFERENCE
    }
    return values, rows, choose(rows)


def report(raw):
    values, rows, candidate = summarize(raw)
    contrast = compare(values, "attention", "local")
    wins = min(contrast["ordinary"], contrast["delayed"]) > 0
    lines = [
        "# Can the model learn which measured outcomes matter?",
        "",
        f"**Nominate {NAMES[candidate]} for independent testing.**"
        if candidate
        else "**Keep the existing controllers.** No new estimator qualified for independent testing.",
        "The [rule](memory-protocol.md) was fixed at `c25dd53` before the first fit.",
        "All six base networks reproduced the ordinary and adaptive comparison",
        "visits exactly. Only the weighting of the reward history changes here.",
        "",
        "## Did exchanging information across time help?",
        "",
        "Attention 18 and Feedforward 18 each have 5,367 parameters, of which",
        "4,058 were frozen. They use the same examples and training schedule.",
        "A row in the feedforward version can compare itself to the latest",
        "outcome. The transformer can also attend to every other measured row.",
        f"Attention changed ordinary reward by {contrast['ordinary']:+.5f} and delayed reward by",
        f"{contrast['delayed']:+.5f}. It won {contrast['first']}/6 ordinary and {contrast['second']}/6 delayed pairs.",
        "Both changes favored attention." if wins else "The comparison did not support an advantage at both timings.",
        "",
        "## What did the controllers do?",
        "",
        "Each score is a mean over six models. Each model sees four starts per",
        "body with or without a 40 ms motor delay. Each row covers 336 primary",
        "visits plus the separate feedback tests. Failures count ordinary planar",
        "crashes, cart falls and quad crashes over 24 visits per mechanism.",
        "A visit can include several restarts. Higher reward is better.",
        "",
        "| Estimator | Ordinary | 40 ms | Ring benefit | Reversal | Moving | Failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for k, values_k in values.items():
        fields = [
            NAMES[k],
            *[f"{values_k[n].mean():+.5f}" for n in ("main", "delayed", "feedback", "reversal", "moving")],
        ]
        fields.append(" / ".join(map(str, values_k["trials_failures"])))
        lines.append("| " + " | ".join(fields) + " |")
    for ref in trust.REFERENCE:
        lines += [
            "",
            f"## Changes from {NAMES[ref]}",
            "",
            "Fits counts improvements out of six at each timing. Minimum is the",
            "worst change in the combined mean after leaving any one body out.",
            "Losses count checks where the mean fell and at least five fits lost.",
            "Negative failure differences mean fewer failures.",
            "",
            "| Estimator | Ordinary | 40 ms | Fits | Minimum | Failures | With delay | Losses |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k, pair in rows.items():
            r = pair[ref]
            fields = [
                NAMES[k],
                f"{r['ordinary']:+.5f}",
                f"{r['delayed']:+.5f}",
                f"{r['first']} / {r['second']}",
                f"{r['minimum']:+.5f}",
                refinement_choice.failures(r["failures"]),
                refinement_choice.failures(r["delayed_failures"]),
                str(len(r["losses"])),
            ]
            lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "## What changed on individual bodies?",
        "",
        "Differences below subtract the adaptive reference and average both",
        "motor timings. Each body contributed equally to the primary score.",
        "",
        "| Body | Fixed 18 | Recency | Feedforward | Attention 18 | Attention 8 | Fixed goals |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for body in screen.trials.BODIES:

        def score(k, b=body):
            return 0.5 * (values[k][b] + values[k]["delayed_" + b]).mean()

        fields = [transfer_results.NAMES[body], *[f"{score(k) - score('adaptive'):+.5f}" for k in rows]]
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "## What was learned?",
        "",
        "Each row describes a past outcome with nine numbers, including",
        "the reward, the pretrained score, age and similarity to the most",
        "recent observation. The network assigns a nonnegative weight",
        "to that row for a single local reward fit. The same fit scores",
        "every command. Recency learns 18 numbers that depend only on age.",
        "Fixed 18 uses the same weight for every real outcome.",
        "",
        "We kept all the original actions and observations. Half of the",
        "episodes retained their original goals, a quarter had a surprise",
        "goal change and the rest had drift. The fixed-goal control kept",
        "all the original goals. Each estimator received 1,024 additional",
        "updates. Training compares the predicted rewards at 80 and 160 ms",
        "with the two actual outcomes for each branch. The motion predictors",
        "are identical within each group. None learns during evaluation.",
        "",
        "The starts supported many earlier design decisions. This is a",
        "development comparison on familiar mechanisms. It gives no estimate",
        "of how the best individual checkpoint would do on a new robot.",
        "",
        "[Saved visits](data/memory.json) · [Inference](../../lab/continual/attention/trust.py) ·",
        "[Training](../../lab/continual/attention/fit.py) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    saved = json.loads(screen.SOURCE.read_text())
    content = report(saved)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the memory report")
    else:
        OUTPUT.write_text(content)
    print(summarize(saved)[-1])
