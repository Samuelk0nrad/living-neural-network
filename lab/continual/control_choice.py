"""Choose a global proposal distribution and correction strength on development data only."""

import argparse
import json
from itertools import product

import numpy as np

from ..worlds.base import DT
from . import (
    command_interval,
    latency_selection,
    ring,
    screen,
    selection,
    timing_check,
    transfer_check,
    transfer_results,
)
from . import control_selection as grid

SOURCE = transfer_results.FOLDER / "data" / "control-selection.json"
GUARDS = (*screen.BODIES, "ring", "feedback", "reversal", "moving", "moving_benefit")
PARENT = "p0.001/uniform"


def scores(raw):
    if (
        tuple(raw["bodies"]) != screen.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or raw["lives"] != selection.LIVES
        or raw["duration"] != command_interval.DURATION
        or raw["dt"] != DT
        or raw["delay"] != timing_check.DELAY
        or {k: tuple(v) for k, v in raw["cases"].items()} != grid.CASES
        or [(r["case"], r["init"]) for r in raw["runs"]] != list(product(grid.CASES, selection.INITS))
    ):
        raise ValueError("Unexpected selection group")
    return summarize_runs(raw["runs"], {case: v[1] for case, v in grid.CASES.items()}, latency_selection.seeds)


def summarize_runs(records, ticks_by_case, visits):
    """Use identical paired outcomes for all studies with control_selection.assess."""
    results = {}
    for case, ticks in ticks_by_case.items():
        runs = [r for r in records if r["case"] == case]
        for r in runs:
            draws = visits(r["init"])
            for key in ("trials", "delayed"):
                transfer_results.validate_visits(r[key], draws, bodies=screen.BODIES)
                if any(t["proposals"] != 5000 or t["decisions"] * ticks != command_interval.DURATION for t in r[key]):
                    raise ValueError("Changed planning budget")
            transfer_results.validate_goals(r["goals"], draws)
            if [x["seed"] for x in r["moving"]] != list(draws):
                raise ValueError("Unpaired moving goals")
            transfer_results.validate_scores(r["moving"], ("score", "cross"))
        measures = transfer_results.metrics(runs, mechanisms=screen.BODIES)
        measures["delayed"] = np.array([[t["mean"] for t in r["delayed"]] for r in runs])
        measures["moving"] = np.array([[t["score"] for t in r["moving"]] for r in runs])
        measures["moving_benefit"] = measures["moving"] - np.array([[t["cross"] for t in r["moving"]] for r in runs])
        results[case] = {k: v.mean(axis=1) for k, v in measures.items()}
        for field in ("trials", "delayed"):
            results[case][field + "_failures"] = np.array(
                [
                    sum(t["crashes"] for r in runs for t in r[field] if t["body"] == name)
                    for name in transfer_check.FAILURES
                ]
            )
    return results


def decide(values):
    rows = {}
    base = values["original"]
    ranking = {}
    for k, v in values.items():
        gains = {name: outcomes - base[name] for name, outcomes in v.items()}
        row = rows[k] = {"ordinary": float(v["main"].mean()), "delayed": float(v["delayed"].mean())}
        for name in ("main", "delayed"):
            row[name + "_fits"] = int((gains[name] > 0).sum())
        row["losses"] = [name for name in GUARDS if gains[name].mean() < 0 and (gains[name] < 0).sum() >= 5]
        for field in ("trials", "delayed"):
            row[field + "_failures"] = gains[field + "_failures"].tolist()
        row["minimum"] = float(min(gains["main"].mean(), gains["delayed"].mean()))
        if k not in ("original", PARENT) and row["minimum"] > 0 and min(row["main_fits"], row["delayed_fits"]) >= 5:
            ranking[k] = (len(row["losses"]), sum(x > 0 for x in row["trials_failures"]), -row["minimum"])
    return min(ranking, key=ranking.get) if ranking else None, rows


def report(raw):
    values = scores(raw)
    chosen, rows = decide(values)
    lines = [
        "# Choosing command sizes and reward correction",
        "",
        f"Selected **{chosen or 'none'}** using the [locked rule](control-protocol.md) at `e784d76`.",
        "The [selection record](./data/control-selection.json) covers six existing development fits",
        "and four visits per fit and body. Both main scores use seven bodies. The",
        "new water tanks, crane and tray are absent. All candidates use the same",
        "80 ms mixed-delay weights apart from the 100 ms original. The original",
        "and the unchanged 80 ms parent are comparisons only.",
        "",
        "## Primary scores and failures",
        "",
        "Full slope denotes the training ridge of 0.01. The other prefixes give",
        "the penalty used when fitting the last eight rewards. Radius square",
        "multiplies each vector by its largest absolute value. Three quarters",
        "and half multiply every component by 0.75 or 0.5. Every comparison uses",
        "5,000 proposals over 20 seconds.",
        "",
        "Fits count positive changes versus the 100 ms original. Floor is the",
        "smaller of the ordinary and delayed gains. Failure changes give the",
        "difference in planar crashes, cart falls and quad crashes in that order.",
        "",
        "| Setting | Ordinary | Fits | 40 ms | Fits | Floor | Failures | Delayed failures | Consistent losses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for name, row in rows.items():

        def changes(field, record=row):
            return " / ".join(f"{n:+d}" for n in record[field + "_failures"])

        losses = ", ".join(transfer_results.NAMES.get(k, k.replace("_", " ")) for k in row["losses"]) or "none"
        lines.append(
            f"| {name} | {row['ordinary']:+.4f} | {row['main_fits']}/6 | {row['delayed']:+.4f} | {row['delayed_fits']}/6 | {row['minimum']:+.4f} | {changes('trials')} | {changes('delayed')} | {losses} |"
        )
    lines += [
        "",
        "## Goal changes on development visits",
        "",
        "Feedback benefit subtracts the same task under center feedback. The",
        "reversal and moving goal scores use the last ten seconds.",
        "",
        "| Setting | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in values.items():
        cells = [
            f"{stats[k].mean():+.4f}" for k in ("center", "ring", "feedback", "reversal", "moving", "moving_benefit")
        ]
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = SOURCE.parents[1] / "control-choice.md"
    content = report(json.loads(SOURCE.read_text()))
    if args.check:
        if content != output.read_text():
            raise SystemExit("Regenerate the control choice first")
    else:
        output.write_text(content)
    print(content)
