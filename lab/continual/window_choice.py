"""Audit how changing only the length of the reward fit affects the same policies."""

import argparse
import json
from itertools import product

from . import (
    control_choice,
    latency_selection,
    ring,
    scale_current,
    screen,
    selection,
    transfer_results,
)
from . import reward_window as study

OUTPUT = transfer_results.FOLDER / "reward-window.md"
BASE = f"w{study.DEFAULT}"


def scores(raw):
    if (
        raw["cases"] != study.CASES
        or tuple(raw["inits"]) != selection.INITS
        or tuple(raw["bodies"]) != screen.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or raw["lives"] != selection.LIVES
        or (raw["ticks"], raw["calibration"], raw["proposals"]) != (4, "p0.001", "radius-square")
        or [(r["case"], r["init"]) for r in raw["runs"]] != list(product(study.CASES, selection.INITS))
        or any(r["reward_window"] != study.CASES[r["case"]] for r in raw["runs"])
    ):
        raise ValueError("Unexpected reward history comparison")
    fixed = json.loads(control_choice.SOURCE.read_text())
    for r in raw["runs"]:
        if r["case"] == BASE:
            scale_current.verify_default(r, fixed)
    return control_choice.summarize_runs(raw["runs"], dict.fromkeys(study.CASES, 4), latency_selection.seeds)


def choose(averages, *, windows=None):
    if windows is None:
        windows = {key: (length, 0) for key, length in study.CASES.items()}
    eligible = {}
    for k, row in averages.items():
        margin = min(row["ring"], row["feedback"])
        if (
            margin > 0
            and row["ahead"] >= 5
            and min(row["main"], row["delayed"]) >= -0.02
            and min(row["reversal"], row["moving"], row["moving_benefit"]) >= -0.05
        ):
            length, held = windows[k]
            eligible[k] = (margin, row["main"] + row["delayed"], -length, -held)
    return max(eligible, key=eligible.get) if eligible else None


def describe(values, *, reference=BASE):
    rows = {}
    for case, data in values.items():
        delta = {k: x - values[reference][k] for k, x in data.items()}
        row = rows[case] = {
            k: float(delta[k].mean())
            for k in ("main", "delayed", "ring", "feedback", "reversal", "moving", "moving_benefit")
        }
        row["ahead"] = int((delta["feedback"] > 0).sum())
        row["failures"] = delta["trials_failures"].tolist()
        row["delayed_failures"] = delta["delayed_failures"].tolist()
    return rows


def report(rows):
    winner = choose(rows)
    lines = [
        "# How much reward history should we use?",
        "",
        f"**Select {study.CASES[winner]} outcomes for an independent test.**"
        if winner
        else "**Keep eight outcomes. No alternative met all selection checks.**",
        "This study reuses the same six development files and changes only",
        "how many recent measured outcomes enter the temporary reward fit",
        "and its calibration. The motion forecast and sensor weighting always",
        "use eight transitions. No stored model weights change.",
        "",
        "An [earlier comparison](file-results.md) found better average control",
        "on fit 341 but weaker use of feedback for a ring goal. The",
        "[capacity study](capacity.md) found that training with more history",
        "helped this objective at the cost of other abilities. Here, we",
        "separate how long the model remembers rewards from how long it",
        "remembers movements. This follow-up was planned at `90cc3ea`.",
        "",
        "All numbers are changes relative to eight outcomes. The first two",
        "columns average seven bodies. The goal measures use the final ten",
        "seconds. Benefit compares matching goal feedback with center",
        "feedback. Fits count positive changes in ring feedback benefit.",
        "",
        "| Rows | Ordinary | 40 ms | Ring | Benefit | Fits | Reversal | Moving | Moving benefit |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n, r in rows.items():
        lines.append(
            f"| {study.CASES[n]} | {r['main']:+.4f} | {r['delayed']:+.4f} | {r['ring']:+.4f} | "
            f"{r['feedback']:+.4f} | {r['ahead']}/6 | {r['reversal']:+.4f} | {r['moving']:+.4f} | {r['moving_benefit']:+.4f} |"
        )
    lines += [
        "",
        "Counts give the change in planar drone crashes, cart falls and",
        "quadcopter crashes, in that order. Negative counts are better.",
        "",
        "| Rows | Memory time | Ordinary | 40 ms delay |",
        "| ---: | ---: | --- | --- |",
    ]
    for n, r in rows.items():
        a, b = [" / ".join(f"{v:+d}" for v in r[field]) for field in ("failures", "delayed_failures")]
        lines.append(f"| {study.CASES[n]} | {80 * study.CASES[n]} ms | {a} | {b} |")
    lines += [
        "",
        "Longer fits take more memory and require solving a larger system.",
        "With penalty 0.001 unchanged, more recent examples can also reduce",
        "the effective strength of regularization. Eight stays the length",
        "of the pretraining labels. Changing this setting can be done without",
        "retraining, but the cost and reward response may depend on the file.",
        "",
        "[Protocol](reward-window-protocol.md) · [Raw trials](./data/reward-window.json) ·",
        "[Runner](../../lab/continual/reward_window.py) · [Decision](../../lab/continual/window_choice.py)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = describe(scores(json.loads(study.SOURCE.read_text())))
    text = report(rows)
    if args.check:
        if OUTPUT.read_text() != text:
            raise SystemExit("Reward window report is out of date")
    else:
        OUTPUT.write_text(text)
    print(choose(rows))
