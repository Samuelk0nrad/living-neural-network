"""Validate and summarize the predeclared general control comparison."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from . import ring, screen
from . import transfer_check as study
from .lifetime import STEPS

FOLDER = Path(__file__).resolve().parents[2] / "research" / "round-6"
SOURCE = FOLDER / "data" / "confirmation.json"
LABELS = {
    "transfer": "Transfer model",
    "centered": "Centered, retrained",
    "live": "Previous live model",
    "path": "Two-step training",
    "neutral": "Zero commands",
    "random": "Random commands",
    "training": "New training only",
    "calibration": "New calibration only",
    "calibrated_path": "Two-step, calibrated",
    "contrast": "Branches, original goals",
    "relabel": "Reached goals, consecutive actions",
    "stronger_penalty": "Transfer, penalty 0.01",
}
NAMES = {
    "main": "Seven-body mean",
    "polar": "Telescoping arm",
    "arm": "Reaching arm",
    "raw_drone": "Planar drone",
    "cartpole": "Cart and pole",
    "tracker": "Tracker",
    "quad": "Quadcopter",
    "rover": "Rover",
    "tray": "Tilting tray",
    "center": "Center",
    "ring": "Ring",
    "feedback": "Ring feedback benefit",
    "reversal": "After reversal",
}
GOALS = ("center", "ring", "feedback", "reversal")


def validate_visits(native, seeds, *, bodies=study.BODIES):
    if [(r["body"], r["seed"]) for r in native] != list(product(bodies, seeds)):
        raise ValueError("Unpaired mechanism trials")
    for row in native:
        crashes = row["crashes"]
        if type(crashes) is not int or not 0 <= crashes <= STEPS or (crashes and row["body"] not in study.FAILURES):
            raise ValueError("Invalid crash count")
    validate_scores(native, ("mean", "early", "late"))


def validate_goals(goals, seeds):
    if [(r["family"], r["seed"]) for r in goals] != list(product(ring.FAMILIES, seeds)):
        raise ValueError("Unpaired goal trials")
    validate_scores(goals, ("center", "ring", "cross", "reversal"))


def validate_scores(rows, keys):
    if any(not -1.00000000001 <= r[key] <= 1.00000000001 for r in rows for key in keys):
        raise ValueError("Invalid reward")


def indexed(raw):
    """Reject missing, duplicate or unpaired records, even if averages look plausible."""
    expected = {key: (source, variant) for source, cases in study.CASES.items() for key, variant in cases.items()}
    if (
        raw["cases"] != study.CASES
        or raw["steps"] != STEPS
        or raw["lives"] != study.LIVES
        or tuple(raw["inits"]) != study.INITS
        or tuple(raw["bodies"]) != study.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or raw["live_init"] != 200
        or set(LABELS) != set(expected)
    ):
        raise ValueError("Unrecognized study design")
    records = {}
    for run in raw["runs"]:
        case, i = run["case"], run["init"]
        source = run["source"]
        if (case, i) in records or expected.get(case) != (source, run["variant"]):
            raise ValueError("Duplicate or unexpected training run")
        if run["parameters"] != (0 if source == "controls" else 4058) or run["updates"] != (
            0 if source in ("controls", "live") else 8192
        ):
            raise ValueError(f"Unexpected network size or training budget for {case}")
        seeds = study.seeds(i)
        native = run["trials"]
        goals = run["goals"]
        validate_visits(native, seeds)
        validate_goals(goals, seeds)
        if source == "controls" and any(r["ring"] != r["cross"] for r in goals):
            raise ValueError("A control responded to feedback")
        records[case, i] = run
    if set(records) != set(product(expected, study.INITS)):
        raise ValueError("Missing or unexpected runs")
    return records


def metrics(runs, *, mechanisms=study.BODIES):
    """Rows are whole fitted models. Each paired trial occupies the same column."""
    native = np.array([[t["mean"] for t in r["trials"]] for r in runs])
    goals = {k: np.array([[t[k] for t in r["goals"]] for r in runs]) for k in ("center", "ring", "cross", "reversal")}
    goals["feedback"] = goals["ring"] - goals.pop("cross")
    split = np.split(native, len(mechanisms), axis=1)
    bodies = dict(zip(mechanisms, split, strict=True))
    main = np.concatenate([bodies[name] for name in screen.BODIES], axis=1)
    return {"main": main, **bodies, **goals}


def paired(candidate, reference, draws, *, inits=study.INITS):
    if candidate.shape != reference.shape or candidate.ndim != 2:
        raise ValueError("Expect paired fit and trial dimensions")
    diff = candidate - reference
    fits = diff.mean(axis=1)
    low, high = np.quantile(fits[draws].mean(axis=1), [0.025, 0.975])
    return {
        "gain": float(fits.mean()),
        "low": float(low),
        "high": float(high),
        "wins": int((diff > 0).sum()),
        "ties": int((diff == 0).sum()),
        "n": int(diff.size),
        "positive": int((fits > 0).sum()),
        "negative": int((fits < 0).sum()),
        "by_init": {str(i): float(v) for i, v in zip(inits, fits, strict=True)},
    }


def decision(diffs, failures):
    main, tray = diffs["main"], diffs["tray"]
    general = main["gain"] > 0 and main["positive"] >= 10
    novel = tray["gain"] > 0 and tray["positive"] >= 10
    losses = [
        key
        for key in (*study.BODIES, "ring", "feedback", "reversal")
        if diffs[key]["gain"] < 0 and diffs[key]["negative"] >= 10
    ]
    increased = [key for key in study.FAILURES if failures["transfer"][key] > failures["centered"][key]]
    return {
        "main": general,
        "new_mechanism": novel,
        "losses": losses,
        "increased": increased,
        "promote": general and not losses and not increased,
    }


def summarize(raw):
    records = indexed(raw)
    draws = np.random.default_rng(600).integers(len(study.INITS), size=(20_000, len(study.INITS)))
    values, failures, scores = {}, {}, {}
    for case in LABELS:
        runs = [records[case, i] for i in study.INITS]
        values[case] = metrics(runs)
        scores[case] = {k: float(values[case][k].mean()) for k in NAMES}
        failures[case] = {
            name: sum(t["crashes"] for r in runs for t in r["trials"] if t["body"] == name) for name in study.FAILURES
        }
    comparisons = {
        case: {k: paired(values["transfer"][k], values[case][k], draws) for k in NAMES}
        for case in LABELS
        if case != "transfer"
    }
    return {
        "fits": len(study.INITS),
        "labels": LABELS,
        "names": NAMES,
        "scores": scores,
        "failures": failures,
        "comparisons": comparisons,
        "decision": decision(comparisons["centered"], failures),
    }


def table(data, reference, names):
    output = [
        f"| Measure | Transfer | {LABELS[reference]} | Difference | 95% interval | Wins | Positive fits |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in names:
        row = data["comparisons"][reference][k]
        output.append(
            f"| {NAMES[k]} | {data['scores']['transfer'][k]:+.4f} | {data['scores'][reference][k]:+.4f} | "
            f"{row['gain']:+.4f} | [{row['low']:+.4f}, {row['high']:+.4f}] | {row['wins']}/{row['n']} | "
            f"{row['positive']}/{data['fits']} |"
        )
    return output


def report(data):
    outcome = data["decision"]
    lines = [
        "# Confirmation results",
        "",
        "Computed from [every paired observation](./data/confirmation.json) by",
        "[transfer_results.py](../../lab/continual/transfer_results.py). See the",
        "[protocol](protocol.md) and [model choice](choice.md) made before this test.",
        "",
        "## Decision",
        "",
        f"- Main criterion passed — {str(outcome['main']).lower()}",
        f"- Separate improvement on the new mechanism — {str(outcome['new_mechanism']).lower()}",
        f"- Consistent losses — {', '.join(NAMES[k] for k in outcome['losses']) or 'none'}",
        f"- Increased failures — {', '.join(NAMES[k] for k in outcome['increased']) or 'none'}",
        f"- Replace the general default — {str(outcome['promote']).lower()}",
        "",
        "## General control and changes of goal",
        "",
        "The first row gives each of the seven familiar mechanisms equal weight.",
        "The tray was reserved for confirmation and is separate. All rewards are",
        "means over 20 seconds except the goal tests, which use the last 10 seconds.",
        "Ring feedback benefit subtracts the ring score of a controller receiving",
        "center feedback from its score under correct ring feedback. Positive values",
        "mean that the feedback helped. Wins count strictly positive paired results.",
        "Intervals resample the 12 fitted pairs, each with its own eight trial seeds,",
        "20,000 times. They describe this set of mechanisms and exclude model search.",
        "",
        *table(data, "centered", NAMES),
        "",
        "## What changed when we removed parts of the method?",
        "",
        "All training variants share the same 4,058 parameters and 8,192 training",
        "updates. The branch variants use 75% more simulator steps during training.",
        "The old live model has fixed weights from training run 200. It is reused",
        "on all 96 trials. The controls have no weights. Failure columns give totals",
        "over 96 visits per body. A single visit can include several resets.",
        "",
        "| Controller | Seven | Tray | Ring | Feedback benefit | Reversal | Planar crashes | Cart falls | Quad crashes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case, label in LABELS.items():
        numbers = [f"{data['scores'][case][k]:+.4f}" for k in ("main", "tray", "ring", "feedback", "reversal")]
        numbers.extend(str(data["failures"][case][k]) for k in study.FAILURES)
        lines.append(f"| {label} | " + " | ".join(numbers) + " |")
    for reference in (
        "live",
        "neutral",
        "random",
        "path",
        "calibration",
        "calibrated_path",
        "relabel",
        "contrast",
        "training",
        "stronger_penalty",
    ):
        lines.extend(
            [
                "",
                f"## Transfer model against {LABELS[reference].lower()}",
                "",
                *table(
                    data,
                    reference,
                    NAMES
                    if reference in ("live", "neutral", "random")
                    else ("main", "tray", "ring", "feedback", "reversal"),
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def load(path=SOURCE):
    return summarize(json.loads(path.read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the saved tables are stale")
    args = parser.parse_args()
    output = FOLDER / "results.md"
    content = report(load())
    if args.check:
        if content != output.read_text():
            raise SystemExit("Regenerate the transfer results first")
    else:
        output.write_text(content)
    print(output)
