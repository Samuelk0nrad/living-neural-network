"""Report the fixed and fitted reward history tests on the same six development files."""

import argparse
import json
from itertools import product

from . import adaptive_reward as study
from . import (
    control_choice,
    latency_selection,
    ring,
    scale_current,
    screen,
    selection,
    transfer_results,
    window_choice,
)

OUTPUT = transfer_results.FOLDER / "adaptive-choice.md"


def summarize(raw):
    if (
        {key: tuple(value) for key, value in raw["cases"].items()} != study.CASES
        or tuple(raw["inits"]) != selection.INITS
        or tuple(raw["bodies"]) != screen.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or raw["lives"] != selection.LIVES
        or (raw["ticks"], raw["calibration"], raw["proposals"]) != (4, "p0.001", "radius-square")
        or [(r["case"], r["init"]) for r in raw["runs"]] != list(product(study.CASES, selection.INITS))
        or any(tuple(r["setting"]) != study.CASES[r["case"]] for r in raw["runs"])
    ):
        raise ValueError("Unexpected adaptive reward study")
    fixed = json.loads(control_choice.SOURCE.read_text())
    for r in raw["runs"]:
        if r["case"] == study.BASE:
            scale_current.verify_default(r, fixed)
    values = control_choice.summarize_runs(raw["runs"], dict.fromkeys(study.CASES, 4), latency_selection.seeds)
    rows = window_choice.describe(values, reference=study.BASE)
    return window_choice.choose(rows, windows=study.CASES), rows


def report(winner, rows):
    lines = [
        "# Can the model estimate when older feedback will help?",
        "",
        f"**Select {winner} for one independent comparison.**"
        if winner
        else "**Keep the existing eight outcomes. No alternative passed.**",
        "The [rule](adaptive-protocol.md) was fixed at `76fbc0e`. All changes",
        "below subtract the eight-outcome reference on the same trained",
        "weights and visits. This is a selection study. Six training files",
        "were evaluated over four starts each at both timings.",
        "",
        "## Learning from previously observed rewards",
        "",
        "The short fit uses eight outcomes. Each long fit uses 16 or 24.",
        "We temporarily exclude the most recent one, two or four outcomes",
        "from both fits. Given those recent readings, which mix would have",
        "predicted their rewards most accurately? We choose the fraction of",
        "the long estimate that minimizes the squared errors on those rows.",
        "Then we include all the recent outcomes in both fits and apply",
        "that fraction to the fitted weights and bias.",
        "",
        "This uses at most 28 real outcomes per decision and up to four",
        "linear solves. A mixture is computed once for the current context,",
        "before evaluating any proposals. Sensor gains use the same eight",
        "observed movements throughout. The controller gets no goal labels.",
        "We also compare a single fixed fit of nine outcomes, the untested",
        "length between eight and ten in the [earlier study](reward-window.md).",
        "",
        "| Setting | Ordinary | 40 ms | Ring | Ring benefit | Fits | Reversal | Moving | Moving benefit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in rows.items():
        lines.append(
            f"| {name} | {r['main']:+.5f} | {r['delayed']:+.5f} | {r['ring']:+.5f} | {r['feedback']:+.5f} | "
            f"{r['ahead']}/6 | {r['reversal']:+.5f} | {r['moving']:+.5f} | {r['moving_benefit']:+.5f} |"
        )
    lines += [
        "",
        "Fits count positive changes in ring feedback benefit. The counts",
        "below give the change in planar crashes, cart falls and quadcopter",
        "crashes in that order. Negative counts are better.",
        "",
        "| Setting | Ordinary | 40 ms delay |",
        "| --- | --- | --- |",
    ]
    for name, r in rows.items():
        a, b = [" / ".join(f"{n:+d}" for n in r[key]) for key in ("failures", "delayed_failures")]
        lines.append(f"| {name} | {a} | {b} |")
    lines += [
        "",
        "[Measured trials](./data/adaptive-reward.json) · [Calibration](../../lab/continual/adaptive_reward.py) ·",
        "[Selection](../../lab/continual/adaptive_choice.py) · [Reproduce](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    choice, rows = summarize(json.loads(study.SOURCE.read_text()))
    text = report(choice, rows)
    if args.check:
        if OUTPUT.read_text() != text:
            raise SystemExit("Adaptive selection report is stale")
    else:
        OUTPUT.write_text(text)
    print(choice)
