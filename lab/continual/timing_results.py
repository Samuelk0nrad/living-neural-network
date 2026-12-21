"""Evaluate the locked timing decision and produce the dashboard tables."""

import argparse
import json
from itertools import product

import numpy as np

from ..worlds.base import DT
from . import command_interval, motor_switch, practice_results, ring, transfer_check
from . import timing_check as study
from . import transfer_results as stats

LABELS = {
    "faster": "80 ms",
    "original": "100 ms",
    "training": "Train 80, act 100 ms",
    "control": "Train 100, act 80 ms",
    "wide": "80 ms, 25 choices",
    "neutral": "Zero commands",
}
NAMES = {
    **practice_results.NAMES,
    "delayed": "Seven bodies with motor delay",
    **{f"delayed_{k}": f"{practice_results.NAMES[k]} with delay" for k in study.BODIES},
}


def indexed(raw):
    if (
        tuple(raw["inits"]) != study.INITS
        or tuple(raw["bodies"]) != study.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or tuple(raw["switch_bodies"]) != motor_switch.BODIES
        or {k: tuple(v) for k, v in raw["cases"].items()} != study.CASES
        or raw["lives"] != study.LIVES
        or raw["duration"] != command_interval.DURATION
        or raw["delay"] != study.DELAY
        or raw["dt"] != DT
        or raw["calibration"] != transfer_check.CALIBRATION
    ):
        raise ValueError("Unrecognized timing protocol")
    rows = {}
    for r in raw["runs"]:
        case, init = r["case"], r["init"]
        if case not in study.CASES or (case, init) in rows:
            raise ValueError("Unexpected or duplicate timing case")
        seeds = study.seeds(init)
        if case in study.PRIMARY:
            # Visit stores per-tick averages, switches use per-command averages.
            practice_results.validate_interventions(r, seeds, tolerance=1e-14)
        _, ticks, mode = study.CASES[case]
        count = {"fixed": 6250, "budget": 5000, None: 0}[mode]
        for field in ("trials", "delayed") if case in study.PRIMARY else ("trials",):
            stats.validate_visits(r[field], seeds, bodies=study.BODIES)
            if any(x["decisions"] * ticks != raw["duration"] or x["proposals"] != count for x in r[field]):
                raise ValueError("Changed timing or candidate budget")
        rows[case, init] = r
    if set(rows) != set(product(study.CASES, study.INITS)):
        raise ValueError("Incomplete timing test")
    return rows


def decision(main, failures):
    guards = (*practice_results.GUARDS, "delayed")
    losses = [k for k in guards if main[k]["gain"] < 0 and main[k]["negative"] >= 10]
    increased = [k for k in transfer_check.FAILURES if failures["faster"][k] > failures["original"][k]]
    better = practice_results.consistent(main["main"])
    return {
        "main": better,
        "losses": losses,
        "increased": increased,
        "promote": better and not losses and not increased,
    }


def summarize(raw):
    rows = indexed(raw)
    draws = np.random.default_rng(609).integers(len(study.INITS), size=(20_000, len(study.INITS)))
    values, failures = {}, {}
    for case in study.CASES:
        runs = [rows[case, i] for i in study.INITS]
        values[case] = practice_results.trial_metrics(runs, interventions=case in study.PRIMARY)
        failures[case] = {
            k: sum(t["crashes"] for r in runs for t in r["trials"] if t["body"] == k) for k in transfer_check.FAILURES
        }
        if case in study.PRIMARY:
            delayed = practice_results.trial_metrics([{"trials": r["delayed"]} for r in runs], interventions=False)
            values[case].update({("delayed" if k == "main" else "delayed_" + k): x for k, x in delayed.items()})
            for k in transfer_check.FAILURES:
                failures[case]["delayed_" + k] = sum(t["crashes"] for r in runs for t in r["delayed"] if t["body"] == k)
    scores = {case: {k: float(a.mean()) for k, a in block.items()} for case, block in values.items()}
    comparisons = {
        case: {k: stats.paired(values["faster"][k], v, draws, inits=study.INITS) for k, v in block.items()}
        for case, block in values.items()
        if case != "faster"
    }
    return {
        "fits": len(study.INITS),
        "labels": LABELS,
        "names": NAMES,
        "scores": scores,
        "failures": failures,
        "comparisons": comparisons,
        "decision": decision(comparisons["original"], failures),
    }


def load(path=study.SOURCE):
    return summarize(json.loads(path.read_text()))


def report(summary):
    d = summary["decision"]
    lines = [
        "# Control interval measurements",
        "",
        "These tables use [every visit](./data/timing-check.json) in the",
        "[locked experiment](timing-protocol.md). Each change subtracts the",
        "comparison from the 80 ms candidate. Intervals use 20,000 resamples",
        "of 12 whole training runs. Ties count as zero wins.",
        "",
        "## Decision",
        "",
        f"- Consistent gain over 100 ms — {str(d['main']).lower()}",
        f"- Consistent losses — {', '.join(NAMES[k] for k in d['losses']) or 'none'}",
        f"- Increased failures — {', '.join(NAMES[k] for k in d['increased']) or 'none'}",
        f"- Adopt 80 ms — {str(d['promote']).lower()}",
        "",
        "## Scores",
        "",
        "| Controller | Seven | Tray | Crane | Planar crashes | Cart falls | Quad crashes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for field in ("", "delayed_"):
        for key, label in LABELS.items():
            if field and key not in study.PRIMARY:
                continue
            if field:
                label += " with delay"
            metrics = ("delayed" if field else "main", field + "tray", field + "crane")
            cells = [f"{summary['scores'][key][k]:+.4f}" for k in metrics]
            cells.extend(str(summary["failures"][key][field + k]) for k in transfer_check.FAILURES)
            lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "All visits last 1,000 ticks or 20 seconds. The two main controllers",
        "consider 5,000 proposals each. Each failure column counts resets",
        "across 96 visits to that body. The delay adds 40 ms on every motor.",
        "The tray and crane stay outside the seven-body average.",
        "",
        "Generated tasks score the last 500 ticks, including the time between",
        "commands. The agent receives one reading and one reward per command.",
        "A motor reversal effect subtracts unchanged from switched performance.",
    ]
    for case, items in summary["comparisons"].items():
        lines += [
            "",
            f"## 80 ms against {LABELS[case]}",
            "",
            "| Measure | 80 ms | Reference | Change | 95% interval | Paired wins | Fits ahead |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k, r in items.items():
            lines.append(
                f"| {NAMES[k]} | {summary['scores']['faster'][k]:+.4f} | {summary['scores'][case][k]:+.4f} | "
                f"{r['gain']:+.4f} | [{r['low']:+.4f}, {r['high']:+.4f}] | {r['wins']}/{r['n']} | {r['positive']}/12 |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = stats.FOLDER / "timing-results.md"
    content = report(load())
    if args.check:
        if content != output.read_text():
            raise SystemExit("Regenerate the timing report first")
    else:
        output.write_text(content)
    print(output)
