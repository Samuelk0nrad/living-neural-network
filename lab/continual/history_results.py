"""Report whether the adaptive history rule works across newly trained models."""

import argparse
import json
import re

from . import control_results, motion_results, practice_results, transfer_results
from . import history_check as study
from . import latency_results as paired

LABELS = {"adaptive": "Adaptive history", "original": "Fixed history", "neutral": "Zero commands"}
OUTPUT = transfer_results.FOLDER / "history-results.md"


def summarize(raw):
    if raw["chosen"] != study.CHOSEN or any(tuple(r["recipe"]) != study.CASES.get(r["case"]) for r in raw["runs"]):
        raise ValueError("Unexpected history rule")
    rows = paired.indexed(raw, protocol=study)
    hashes = []
    for i in study.INITS:
        digest = rows["original", i]["sha256"]
        if (
            not re.fullmatch("[0-9a-f]{64}", digest)
            or rows["adaptive", i]["sha256"] != digest
            or rows["neutral", i]["sha256"] is not None
        ):
            raise ValueError("Expected identical trained weights within each pair")
        hashes.append(digest)
    if len(set(hashes)) != len(study.INITS):
        raise ValueError("Reused training file")
    scores, failures, comparisons = paired.compare(
        rows, study, "adaptive", 619, extra_metrics=control_results.after_swap
    )
    outcome = paired.adoption(comparisons, failures, "adaptive", ("tanks", "tanks_after", "wheel"))
    for name in ("feedback", "reversal"):
        outcome[name] = practice_results.consistent(comparisons["original"][name])
    return {
        "fits": len(study.INITS),
        "labels": LABELS,
        "names": motion_results.NAMES,
        "scores": scores,
        "failures": failures,
        "comparisons": comparisons,
        "decision": outcome,
    }


def load(path=study.SOURCE):
    return summarize(json.loads(path.read_text()))


def report(summary):
    d = summary["decision"]
    effect = summary["comparisons"]["original"]["effect"]
    lines = [
        "# Does the same feedback rule work after retraining?",
        "",
        "**Recommend adaptive reward history for future fits.**"
        if d["promote"]
        else "**Keep the eight-outcome reference for general use.**",
        "Twelve new networks each ran twice with identical weights. The",
        "reference always uses up to eight rewards. The alternative uses",
        "the [same rule as adaptive 341](adaptive-choice.md) to estimate",
        "how much older feedback to include. The model still learns about",
        "motion from eight movements. We did not select a new checkpoint.",
        "",
        "The [protocol](history-protocol.md) was fixed at `ce3574d` before",
        "training. Each pair had eight new starting conditions per body.",
        "The [individual file comparison](adaptive-results.md) used",
        "different starts and is excluded from all these numbers.",
        "",
        "## How well did it transfer?",
        "",
        "| Measure | Mean change | 95% interval | Fits ahead | Consistent improvement |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for k in ("main", "delayed", "feedback", "reversal", "moving", "moving_benefit"):
        row = summary["comparisons"]["original"][k]
        lines.append(
            f"| {motion_results.NAMES[k]} | {row['gain']:+.4f} | [{row['low']:+.4f}, {row['high']:+.4f}] | "
            f"{row['positive']}/12 | {'Yes' if practice_results.consistent(row) else 'No'} |"
        )
    lines += [
        "",
        "A gain must be positive on average and in at least ten training",
        "pairs to count as consistent. The two primary scores and the",
        "failure checks below determine the recommendation. Consistent",
        "gains on a goal task alone cannot qualify the method.",
        "",
        "## What happened when the motor delay changed?",
        "",
        "The second-half scores themselves were close. The adaptive",
        "controller started from a stronger result without the surprise.",
        "Compared with its own undisturbed second half, it lost more",
        f"reward when the delay appeared in {effect['negative']} of the 12 pairs. The",
        f"additional loss was {-effect['gain']:.4f}, with a 95% resampling interval from",
        f"{-effect['high']:.4f} to {-effect['low']:.4f}. This diagnostic is outside the decision checks,",
        "which use the actual reward during the delay.",
        "",
    ]
    lines.extend(motion_results.tables(summary, study, "adaptive", "Recommend adaptive history across fits"))
    lines += [
        "",
        "[All visits](./data/history-check.json) · [Evaluation](../../lab/continual/history_check.py) ·",
        "[Analysis](../../lab/continual/history_results.py) · [Reproduce](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    summary = load()
    content = report(summary)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the history report")
    else:
        OUTPUT.write_text(content)
    print(summary["decision"])
