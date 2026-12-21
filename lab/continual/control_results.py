"""Audit the fresh control trials, including timing and unseen tank goals."""

import argparse
import json

import numpy as np

from . import control_check as study
from . import latency_results as paired
from . import practice_results, transfer_check, transfer_results

LABELS = {
    "candidate": "Scaled proposals",
    "original": "Original 100 ms",
    "parent": "Variable delay, uniform",
    "neutral": "Zero commands",
}
NAMES = {
    **paired.NAMES,
    "tanks": "Connected tanks",
    "tanks_after": "Tanks after target swap",
    **{f"{k}_tanks": f"Connected tanks, {name.lower()}" for k, name in paired.SCENARIOS.items() if k != "trials"},
}


def indexed(raw):
    if raw["chosen"] != study.CHOSEN or any(
        tuple(row["recipe"]) != study.CASES.get(row["case"]) for row in raw["runs"]
    ):
        raise ValueError("Unrecognized control recipe")
    return paired.indexed(raw, protocol=study)


def after_swap(runs):
    return {"tanks_after": np.array([[v["late"] for v in r["trials"] if v["body"] == "tanks"] for r in runs])}


def decision(comparisons, failures):
    outcome = paired.adoption(comparisons, failures, "candidate", ("tanks", "tanks_after"))
    consistent = practice_results.consistent
    return {
        **outcome,
        "sampling": consistent(comparisons["parent"]["both"]),
        "tanks": consistent(comparisons["original"]["tanks"]),
        "tanks_after": consistent(comparisons["original"]["tanks_after"]),
    }


def summarize(raw):
    scores, failures, comparisons = paired.compare(indexed(raw), study, "candidate", 612, extra_metrics=after_swap)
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
        "# Candidate command distribution measurements",
        "",
        "These tables use [every measured visit](./data/control-check.json)",
        "in the [locked comparison](control-protocol.md). Each change subtracts",
        "the named comparison from the selected 80 ms controller. The parent",
        "uses the identical weights and uniform command proposals. Intervals",
        "resample 12 whole training runs 20,000 times. Ties are not wins.",
        "",
        "## Decision",
        "",
    ]
    criteria = {
        "main": "Ordinary gain over original",
        "delayed": "40 ms gain over original",
        "sampling": "Equal-condition gain over uniform",
        "tanks": "Tank gain over original",
        "tanks_after": "Tank gain after target swap over original",
    }
    for k, label in criteria.items():
        lines.append(f"- {label} consistent — {str(d[k]).lower()}")
    lines += [
        f"- Consistent losses — {', '.join(NAMES[k] for k in d['losses']) or 'none'}",
        f"- Increased ordinary failures — {', '.join(NAMES[k] for k in d['increased']) or 'none'}",
        f"- Adopt scaled proposals — {str(d['promote']).lower()}",
        "",
        "## Scores and failures",
        "",
        "The seven-body mean excludes the tray, crane and tanks. Each visit",
        "lasts 20 seconds. The final condition scores only the last ten seconds",
        "after the delay begins. Failures cover all 20 seconds, across 96 visits",
        "per body. Zero motor commands have the same effect under any added delay.",
        "",
        "| Condition | Controller | Seven | Tray | Crane | Tanks | Planar crashes | Cart falls | Quad crashes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, title in paired.SCENARIOS.items():
        prefix = "" if condition == "trials" else condition + "_"
        for key, label in LABELS.items():
            if condition not in study.conditions(key):
                continue
            fields = (condition if prefix else "main", prefix + "tray", prefix + "crane", prefix + "tanks")
            cells = [f"{summary['scores'][key][k]:+.4f}" for k in fields]
            cells.extend(str(summary["failures"][key][prefix + k]) for k in transfer_check.FAILURES)
            lines.append("| " + title + " | " + label + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Equal average pairs each ordinary trial with its 40 ms counterpart.",
        "The effect of a surprise subtracts the matching unchanged second half.",
        "Tank targets swap at ten seconds in every condition. Tanks after target",
        "swap uses ordinary timing. Other goal and motor tests use ordinary timing.",
    ]
    for key, metrics in summary["comparisons"].items():
        lines += [
            "",
            f"## Scaled proposals against {LABELS[key].lower()}",
            "",
            "| Measure | Scaled | Reference | Change | 95% interval | Paired wins | Fits ahead |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k, r in metrics.items():
            lines.append(
                f"| {NAMES[k]} | {summary['scores']['candidate'][k]:+.4f} | {summary['scores'][key][k]:+.4f} | "
                f"{r['gain']:+.4f} | [{r['low']:+.4f}, {r['high']:+.4f}] | {r['wins']}/{r['n']} | {r['positive']}/12 |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = transfer_results.FOLDER / "control-results.md"
    content = report(load())
    if args.check:
        if content != output.read_text():
            raise SystemExit("Regenerate the control report first")
    else:
        output.write_text(content)
    print(output)
