"""Compare prediction accuracy on generated worlds and control of the seven other bodies."""

import argparse
import json
import re

import numpy as np

from .. import selection, transfer_results
from ..data import SHAPES
from . import scale, scale_choice, trust, unseen
from .scale_choice import table

OUTPUT = trust.FOLDER / "unseen.md"


def summarize(raw, full, *, regenerate=False):
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(unseen.settings())).items()):
        raise ValueError("Unexpected validation setup")
    results = scale_choice.summarize(full)[0]
    files = {(fit["case"], fit["init"]): fit for fit in full["training"]}
    training = {fit["data"] for fit in files.values()}
    samples = set()
    metrics = {}
    for (k, i), row in zip(unseen.KEYS, raw["runs"], strict=True):
        if (row["case"], row["init"], row["sha256"]) != (k, i, files[k, i]["sha256"]):
            raise ValueError("Missing or different weights")
        if not re.fullmatch("[0-9a-f]{64}", row["data"]) or row["data"] in training:
            raise ValueError("Unexpected experimental inputs")
        samples.add(row["data"])
        x = np.asarray(row["by_layout"])
        if x.shape != (len(SHAPES), len(unseen.METRICS)) or not np.isfinite(x).all():
            raise ValueError("Different layout count or invalid measurement")
        if (np.delete(x, 2, axis=1) < 0).any() or (x[:, -2] > 1).any() or (x[:, -1] > 2).any():
            raise ValueError("Invalid metric")
        if np.any(x[:, 2] ** 2 > x[:, 1] + 1e-14):
            raise ValueError("Bias exceeds the root mean squared error")
        if np.any(x[:, 0] + 1e-14 < 0.5 * (x[:, 3] + 15 * x[:, 4])):
            raise ValueError("Reward loss exceeds total loss")
        metrics[k, i] = dict(zip(unseen.METRICS, x.mean(0).tolist(), strict=True))
    if len(samples) != 1 or (regenerate and unseen.validation()[1] not in samples):
        raise ValueError("Unequal simulated examples")
    values = {}
    for k in scale.CASES:
        v = results[k + "/adaptive"]
        values[k] = {m: np.array([metrics[k, i][m] for i in selection.INITS]) for m in unseen.METRICS}
        values[k].update({a: v[a] for a in ("main", "delayed", *scale.screen.trials.BODIES)})
        values[k]["training"] = np.array([files[k, i]["losses"][-1] for i in selection.INITS])
    return values


def changes(values, pairs):
    results = []
    for a, b in pairs:
        left, right = values[a], values[b]
        better = left["loss"] < right["loss"]
        accurate = left["cost"] < right["cost"]
        control = (left["main"] > right["main"]) & (left["delayed"] > right["delayed"])
        results.append(np.stack([better, better & control, accurate, accurate & control, control]))
    observations = np.concatenate(results, axis=1)
    return [int(x) for x in observations.sum(1)], observations.shape[-1]


def comparisons():
    for a, b in (
        ("fresh", "replay"),
        ("small", "fresh"),
        ("medium", "small"),
        ("large", "medium"),
        ("largest", "large"),
    ):
        yield f"{a.capitalize()} vs {b}", [(f"{a}-{mode}", f"{b}-{mode}") for mode in scale.MODES]
    for a, b in (("attention", "original"), ("signed", "original"), ("signed", "attention")):
        yield f"{a.capitalize()} vs {b}", [(f"{size}-{a}", f"{size}-{b}") for size in scale.REGIMES]


def report(values):
    lines = [
        "# Can a prediction test tell which model will control a new body?",
        "",
        "These data describe all 108 [GPU fits](scale.md) on the same fresh",
        "4,096 generated lives. The 32,768 forks span all four training",
        "families, four layouts and both delays. We did this diagnostic",
        "after seeing some control outcomes, including the poor performance",
        "of the largest original predictor on fit 344. An initial check of 128",
        "other lives used a different seed. Neither test affects selection.",
        "",
        "## Which improvements carried over?",
        "",
        "Compare the same seed across each indicated change. Count a control win",
        "only when mean reward improved on the seven evaluation bodies with",
        "ordinary motors and with a 40 ms delay. The two middle pairs of columns",
        "show how often a prediction metric improved and how many of those gains",
        "also won at both control timings. Lower loss and cost are better.",
        "The same seeds recur across comparisons.",
        "",
        "| Change | Pairs | Lower prediction loss | Also won both | Lower decision cost | Also won both | Won both in total |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, pairs in comparisons():
        counts, n = changes(values, pairs)
        lines.append(table(title, n, *counts))
    lines += [
        "",
        "## What did the models predict?",
        "",
        "The first loss is measured on the final 1,024 optimizer updates.",
        "Validation applies the same two-step objective after freezing the model.",
        "Motion, reward and reward advantage errors are root mean squared errors.",
        "Motion compares changes in the original sensor units. Advantage is the",
        "mean reward with a command held twice minus the mean with zero drive.",
        "Correct counts choices between those two commands with half credit",
        "for ties. Cost is lost reward relative to the better command.",
        "",
        "The final two columns switch to actual control with Adaptive 8/16 and",
        "a menu of 19 or 21 commands, averaged across six fits. The validation",
        "loss uses the training setting of eight outcomes, penalty 0.01 and",
        "no test-time calibration. A validation pair tests the generator's own",
        "reward. In control, each evaluation body supplies its own objective.",
        "",
        "| Model | Train | Validation | Motion | Reward | Advantage | Correct | Cost | Ordinary | 40 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    header = lines[-2:]

    def row(title, v):
        return table(
            title,
            f"{v['training']:.5f}",
            f"{v['loss']:.5f}",
            *[f"{np.sqrt(v[k]):.5f}" for k in ("motion_mse", "reward_mse", "gap_mse")],
            f"{100 * v['correct']:.2f}%",
            f"{v['cost']:.6f}",
            f"{v['main']:+.5f}",
            f"{v['delayed']:+.5f}",
        )

    for k, scores in values.items():
        lines.append(row(k, {a: v.mean() for a, v in scores.items()}))
    lines += [
        "",
        "## Why look at the million-weight model?",
        "",
        "Fit 344 prompted this diagnostic. The first six rows compare the same",
        "algorithm across different training seeds. The final row uses the same",
        "training seed and starts as 344 with fewer weights.",
        "",
        *header,
    ]
    current = values["largest-original"]
    for i, init in enumerate(selection.INITS):
        lines.append(row(f"1,079,610 · {init}", {k: v[i] for k, v in current.items()}))
    i = selection.INITS.index(344)
    matched = values["large-original"]
    lines.append(row("277,818 · 344", {k: v[i] for k, v in matched.items()}))
    lines += [
        "",
        "Ordinary scores on the four identical starts for fit 344.",
        "",
        "| Body | 1,079,610 | 277,818 | Difference |",
        "| --- | ---: | ---: | ---: |",
    ]
    for b in scale.screen.trials.BODIES:
        lines.append(
            table(
                transfer_results.NAMES[b],
                f"{current[b][i]:+.4f}",
                f"{matched[b][i]:+.4f}",
                f"{current[b][i] - matched[b][i]:+.4f}",
            )
        )
    cost = current["cost"]
    lines += [
        "",
        f"By decision cost this file ranked {1 + int((cost < cost[i]).sum())} of six among the largest",
        "original predictors. A small prediction error on the generator alone is",
        "insufficient to certify performance on a different body. The control",
        "comparisons also change the states visited, so they cannot isolate the",
        "cause of a poor run.",
        "",
        "The measurements use the exported weights in double precision on CPU.",
        "The validation seed is 732311. [Archive](data/unseen.json) ·",
        "[Calculation](../../lab/continual/attention/unseen.py) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Reconstruct all validation samples")
    args = parser.parse_args()
    saved, full = [json.loads(path.read_text()) for path in (unseen.SOURCE, scale.SOURCE)]
    content = report(summarize(saved, full, regenerate=args.verify))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the prediction results")
    else:
        OUTPUT.write_text(content)
