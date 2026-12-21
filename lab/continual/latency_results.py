"""Audit new timing shifts on equally weighted mechanism and training-run blocks."""

import argparse
import json
from itertools import product

import numpy as np

from ..worlds.base import DT
from . import (
    command_interval,
    motor_switch,
    practice_results,
    ring,
    screen,
    transfer_check,
)
from . import latency_check as study
from . import transfer_results as stats

LABELS = {
    "variable": "Variable delay",
    "original": "Original 100 ms",
    "fast": "Clean 80 ms",
    "constant": "Fixed 20 ms training delay",
    "joint": "Fixed 40 ms, 100 ms steps",
    "neutral": "Zero commands",
}
SCENARIOS = {"trials": "Ordinary", "delayed": "40 ms delay", "long": "60 ms delay", "change": "60 ms begins halfway"}
NAMES = {
    **practice_results.NAMES,
    "both": "Equal average, ordinary and 40 ms",
    "delayed": "Seven bodies with 40 ms delay",
    "long": "Seven bodies with 60 ms delay",
    "change": "New 60 ms delay, final 10 s",
    "effect": "Effect of new delay, final 10 s",
    **{
        f"{k}_{n}": f"{practice_results.NAMES[n]}, {SCENARIOS[k].lower()}"
        for k in ("delayed", "long", "change")
        for n in study.BODIES
    },
}


def indexed(raw, *, protocol=study):
    if (
        tuple(raw["inits"]) != protocol.INITS
        or tuple(raw["bodies"]) != protocol.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or tuple(raw["switch_bodies"]) != motor_switch.BODIES
        or {k: tuple(v) for k, v in raw["cases"].items()} != protocol.CASES
        or raw["lives"] != protocol.LIVES
        or raw["duration"] != command_interval.DURATION
        or raw["delays"] != protocol.DELAYS
        or raw["dt"] != DT
        or (protocol is study and raw["calibration"] != transfer_check.CALIBRATION)
    ):
        raise ValueError("Unrecognized latency protocol")
    rows = {}
    for r in raw["runs"]:
        case, init = r["case"], r["init"]
        if case not in protocol.CASES or (case, init) in rows:
            raise ValueError("Unexpected or duplicate training run")
        seeds = protocol.seeds(init)
        if case in protocol.PRIMARY:
            practice_results.validate_interventions(r, seeds, tolerance=1e-14)
        ticks = protocol.CASES[case][1]
        count = 0 if case == "neutral" else 5000
        if set(r).intersection(SCENARIOS) != set(protocol.conditions(case)):
            raise ValueError("Unexpected set of delay conditions")
        for field in protocol.conditions(case):
            stats.validate_visits(r[field], seeds, bodies=protocol.BODIES)
            if any(x["decisions"] * ticks != raw["duration"] or x["proposals"] != count for x in r[field]):
                raise ValueError("Unexpected proposal count or duration")
        if "change" in r:
            for a, b in zip(r["trials"], r["change"], strict=True):
                if a["early"] != b["early"] or abs((b["mean"] - a["mean"]) * 2 - (b["late"] - a["late"])) > 1e-12:
                    raise ValueError("Unequal histories before onset of delayed commands")
        rows[case, init] = r
    if set(rows) != set(product(protocol.CASES, protocol.INITS)):
        raise ValueError("Incomplete latency test")
    return rows


def by_body(runs, condition, key, *, bodies=study.BODIES):
    return {name: np.asarray([[x[key] for x in r[condition] if x["body"] == name] for r in runs]) for name in bodies}


def seven(values):
    return np.concatenate([values[k] for k in screen.BODIES], axis=1)


def measurements(rows, case, *, protocol=study):
    runs = [rows[case, i] for i in protocol.INITS]
    values = practice_results.trial_metrics(runs, interventions=case in protocol.PRIMARY, mechanisms=protocol.BODIES)
    failures = {}
    for condition in protocol.conditions(case):
        prefix = "" if condition == "trials" else condition + "_"
        for k in transfer_check.FAILURES:
            failures[prefix + k] = sum(t["crashes"] for r in runs for t in r[condition] if t["body"] == k)
        if condition == "trials":
            continue
        scores = by_body(runs, condition, "late" if condition == "change" else "mean", bodies=protocol.BODIES)
        values.update({prefix + k: v for k, v in scores.items()})
        values[condition] = seven(scores)
    if "delayed" in values:
        # Keep each trial as one paired observation across both timing conditions.
        values["both"] = (values["main"] + values["delayed"]) / 2
    if "change" in values:
        values["effect"] = values["change"] - seven(by_body(runs, "trials", "late"))
    return values, failures


def adoption(comparisons, failures, candidate, extra=()):
    main = comparisons["original"]
    guards = (*practice_results.GUARDS, "long", "change", *extra)
    losses = [k for k in guards if main[k]["gain"] < 0 and main[k]["negative"] >= 10]
    increased = [k for k in transfer_check.FAILURES if failures[candidate][k] > failures["original"][k]]
    consistent = practice_results.consistent
    regular, delayed = consistent(main["main"]), consistent(main["delayed"])
    return {
        "main": regular,
        "delayed": delayed,
        "losses": losses,
        "increased": increased,
        "promote": regular and delayed and not losses and not increased,
    }


def decision(comparisons, failures):
    return {
        **adoption(comparisons, failures, "variable"),
        "varying": practice_results.consistent(comparisons["constant"]["both"]),
    }


def compare(rows, protocol, candidate, resample_seed, *, extra_metrics=None):
    draws = np.random.default_rng(resample_seed).integers(len(protocol.INITS), size=(20_000, len(protocol.INITS)))
    values, failures = {}, {}
    for case in protocol.CASES:
        values[case], failures[case] = measurements(rows, case, protocol=protocol)
        if extra_metrics:
            values[case].update(extra_metrics([rows[case, i] for i in protocol.INITS]))
    scores = {case: {k: float(a.mean()) for k, a in block.items()} for case, block in values.items()}
    comparisons = {
        case: {k: stats.paired(values[candidate][k], v, draws, inits=protocol.INITS) for k, v in block.items()}
        for case, block in values.items()
        if case != candidate
    }
    return scores, failures, comparisons


def summarize(raw):
    scores, failures, comparisons = compare(indexed(raw), study, "variable", 610)
    return {
        "fits": len(study.INITS),
        "labels": LABELS,
        "names": NAMES,
        "scores": scores,
        "failures": failures,
        "comparisons": comparisons,
        "decision": decision(comparisons, failures),
    }


def load(path=study.SOURCE):
    return summarize(json.loads(path.read_text()))


def report(summary):
    d = summary["decision"]
    lines = [
        "# Motor delay measurements",
        "",
        "These tables use [every visit](./data/latency-check.json) in the",
        "[locked experiment](latency-protocol.md). Each change subtracts",
        "the named comparison from variable-delay training. Intervals use",
        "20,000 resamples of 12 whole training runs. Ties are not wins.",
        "",
        "## Decision",
        "",
        f"- Consistent ordinary gain over original — {str(d['main']).lower()}",
        f"- Consistent gain at 40 ms over original — {str(d['delayed']).lower()}",
        f"- Equal-condition gain over fixed 20 ms consistent — {str(d['varying']).lower()}",
        f"- Consistent losses — {', '.join(NAMES[k] for k in d['losses']) or 'none'}",
        f"- Increased ordinary failures — {', '.join(NAMES[k] for k in d['increased']) or 'none'}",
        f"- Adopt variable delay — {str(d['promote']).lower()}",
        "",
        "## Scores and failures",
        "",
        "The seven-body mean excludes both tray and crane. A visit lasts",
        "20 seconds. In the last condition the delay begins after ten seconds",
        "and scores cover the final ten seconds. Failure counts always include",
        "all 20 seconds of all 96 visits to a body. Zero motor commands have",
        "the same effect with any static delay and are measured once.",
        "",
        "| Condition | Controller | Seven | Tray | Crane | Planar crashes | Cart falls | Quad crashes |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, title in SCENARIOS.items():
        field = "" if condition == "trials" else condition + "_"
        for key, label in LABELS.items():
            if condition not in study.conditions(key):
                continue
            keys = (condition if field else "main", field + "tray", field + "crane")
            cells = [f"{summary['scores'][key][k]:+.4f}" for k in keys]
            cells.extend(str(summary["failures"][key][field + k]) for k in transfer_check.FAILURES)
            lines.append("| " + title + " | " + label + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "The equal average gives half the weight to ordinary and half",
        "to 40 ms. We average those two outcomes per matched start.",
        "The effect of the new delay subtracts each controller's ordinary",
        "late score from its own score after the unexpected change.",
        "Motor reversal and new goal checks use ordinary motor timing.",
    ]
    for case, items in summary["comparisons"].items():
        lines += [
            "",
            f"## Variable against {LABELS[case].lower()}",
            "",
            "| Measure | Variable | Reference | Change | 95% interval | Paired wins | Fits ahead |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k, r in items.items():
            lines.append(
                f"| {NAMES[k]} | {summary['scores']['variable'][k]:+.4f} | {summary['scores'][case][k]:+.4f} | "
                f"{r['gain']:+.4f} | [{r['low']:+.4f}, {r['high']:+.4f}] | {r['wins']}/{r['n']} | {r['positive']}/12 |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = stats.FOLDER / "latency-results.md"
    content = report(load())
    if args.check:
        if content != output.read_text():
            raise SystemExit("Regenerate the latency report first")
    else:
        output.write_text(content)
    print(output)
