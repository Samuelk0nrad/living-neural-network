"""Paired measures of exposure, adaptation and recovery under the practice protocol."""

import argparse
import json
from itertools import product

import numpy as np

from . import motor_switch, planning_check, ring, screen, transfer_check
from . import practice_check as study
from . import transfer_results as stats
from .lifetime import STEPS

LABELS = {
    "practice": "Self-directed practice",
    "base": "Before training",
    "matched": "Random history, same probes",
    "random": "Extra random data",
    "cautious": "Before training, command cost",
    "neutral": "Zero commands",
}
NAMES = {
    **planning_check.NAMES,
    "crane": "Overhead crane",
    "early": "Motor reversal, first 2 s",
    "late": "Motor reversal, last 10 s",
    "steady_early": "Unchanged motors, same 2 s",
    "steady_late": "Unchanged motors, same 10 s",
    "switch_cost_early": "Effect of motor reversal, first 2 s",
    "switch_cost_late": "Effect of motor reversal, last 10 s",
}
GUARDS = (*study.BODIES, "ring", "feedback", "reversal", "moving", "moving_benefit", "early", "late")
SWITCHES = ("early", "late", "steady_early", "steady_late")


def validate_interventions(r, seeds, *, tolerance=0.0):
    stats.validate_goals(r["goals"], seeds)
    if [x["seed"] for x in r["moving"]] != list(seeds) or [(x["body"], x["seed"]) for x in r["switches"]] != list(
        product(motor_switch.BODIES, seeds)
    ):
        raise ValueError("Unpaired switched or moving trials")
    stats.validate_scores(r["moving"], ("score", "cross"))
    stats.validate_scores(r["switches"], SWITCHES)
    same = {(x["body"], x["seed"]): x["late"] for x in r["trials"]}
    if any(abs(same[x["body"], x["seed"]] - x["steady_late"]) > tolerance for x in r["switches"]):
        raise ValueError("Unchanged motor trial differs from native trajectory")


def indexed(raw):
    if (
        tuple(raw["inits"]) != study.INITS
        or tuple(raw["bodies"]) != study.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or tuple(raw["switch_bodies"]) != motor_switch.BODIES
        or tuple(raw["cases"]) != study.CASES
        or raw["lives"] != study.LIVES
        or raw["steps"] != STEPS
        or raw["calibration"] != transfer_check.CALIBRATION
        or raw["rule"] != study.RULE
        or raw["coefficients"] != study.coefficients()
    ):
        raise ValueError("Unrecognized practice protocol")
    rows = {}
    for r in raw["runs"]:
        case, init = r["case"], r["init"]
        if case not in study.CASES or (case, init) in rows:
            raise ValueError("Unexpected or duplicate practice case")
        seeds = study.seeds(init)
        stats.validate_visits(r["trials"], seeds, bodies=study.BODIES)
        if case != "neutral":
            validate_interventions(r, seeds)
        rows[case, init] = r
    if set(rows) != set(product(study.CASES, study.INITS)):
        raise ValueError("Incomplete practice test")
    return rows


def trial_metrics(runs, *, interventions):
    if not interventions:
        values = {
            k: np.asarray([[x["mean"] for x in r["trials"] if x["body"] == k] for r in runs]) for k in study.BODIES
        }
        return {"main": np.concatenate([values[k] for k in screen.BODIES], axis=1), **values}
    values = stats.metrics(runs, mechanisms=study.BODIES)

    def array(by, key):
        return np.asarray([[x[key] for x in r[by]] for r in runs])

    values["moving"] = array("moving", "score")
    values["moving_benefit"] = values["moving"] - array("moving", "cross")
    for key in SWITCHES:
        values[key] = array("switches", key)
    for window in ("early", "late"):
        values["switch_cost_" + window] = values[window] - values["steady_" + window]
    return values


def consistent(change):
    return change["gain"] > 0 and change["positive"] >= 10


def decision(comparisons, failures):
    main = comparisons["base"]
    losses = [k for k in GUARDS if main[k]["gain"] < 0 and main[k]["negative"] >= 10]
    increased = [k for k in transfer_check.FAILURES if failures["practice"][k] > failures["base"][k]]
    return {
        "main": consistent(main["main"]),
        "matched": consistent(comparisons["matched"]["main"]),
        "losses": losses,
        "increased": increased,
        "promote": consistent(main["main"]) and not losses and not increased,
    }


def summarize(raw):
    rows = indexed(raw)
    draws = np.random.default_rng(608).integers(len(study.INITS), size=(20_000, len(study.INITS)))
    values = {
        case: trial_metrics([rows[case, i] for i in study.INITS], interventions=case != "neutral")
        for case in study.CASES
    }
    scores = {case: {k: float(a.mean()) for k, a in block.items()} for case, block in values.items()}
    failures = {
        case: {
            k: sum(t["crashes"] for i in study.INITS for t in rows[case, i]["trials"] if t["body"] == k)
            for k in transfer_check.FAILURES
        }
        for case in study.CASES
    }
    comparisons = {
        case: {k: stats.paired(values["practice"][k], v, draws, inits=study.INITS) for k, v in block.items()}
        for case, block in values.items()
        if case != "practice"
    }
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
    decision = summary["decision"]
    lines = [
        "# Practice measurements",
        "",
        "These tables use [every visit](./data/practice-check.json) in the",
        "[locked experiment](practice-protocol.md). Differences subtract the named",
        "comparison from self-directed practice. Intervals use 20,000 resamples of",
        "the 12 whole training runs. A win is strictly positive.",
        "",
        "## Decision",
        "",
        f"- Consistent gain over base — {str(decision['main']).lower()}",
        f"- Consistent gain over matched random histories — {str(decision['matched']).lower()}",
        f"- Consistent losses — {', '.join(NAMES[k] for k in decision['losses']) or 'none'}",
        f"- Increased failures — {', '.join(NAMES[k] for k in decision['increased']) or 'none'}",
        f"- Adopt practice — {str(decision['promote']).lower()}",
        "",
        "## Scores",
        "",
        "| Controller | Seven | Tray | Crane | Ring | Reversal | Moving | Planar crashes | Cart falls | Quad crashes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        scores = summary["scores"][key]
        cells = [
            f"{scores[k]:+.4f}" if k in scores else "—" for k in ("main", "tray", "crane", "ring", "reversal", "moving")
        ]
        cells.extend(str(summary["failures"][key][k]) for k in transfer_check.FAILURES)
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "The seven-body average excludes both the tray and the new crane.",
            "Failure counts include every reset over 96 visits per body.",
            "Changed goals use the final ten seconds. The paired motor tests",
            "use three named bodies, giving 288 visits. A reversal effect",
            "is the switched score minus the unchanged score over the same",
            "window. Higher is better, including for that difference.",
        ]
    )
    for case, items in summary["comparisons"].items():
        lines.extend(
            [
                "",
                f"## Practice against {LABELS[case].lower()}",
                "",
                "| Measure | Practice | Reference | Change | 95% interval | Paired wins | Fits ahead |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k, r in items.items():
            lines.append(
                f"| {NAMES[k]} | {summary['scores']['practice'][k]:+.4f} | {summary['scores'][case][k]:+.4f} | "
                f"{r['gain']:+.4f} | [{r['low']:+.4f}, {r['high']:+.4f}] | {r['wins']}/{r['n']} | {r['positive']}/12 |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = stats.FOLDER / "practice-results.md"
    content = report(load())
    if args.check:
        if content != output.read_text():
            raise SystemExit("Regenerate the practice report first")
    else:
        output.write_text(content)
    print(output)
