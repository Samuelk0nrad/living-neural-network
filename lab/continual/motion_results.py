"""Report confirmation of one shared change to the training loss."""

import argparse
import json

from . import control_results, transfer_check, transfer_results
from . import latency_results as paired
from . import motion_check as study

LABELS = {"effect": "Motion difference", "original": "Previous 80 ms", "neutral": "Zero commands"}
NAMES = {
    **control_results.NAMES,
    "wheel": "Reaction wheel",
    **{f"{k}_wheel": f"Reaction wheel, {title.lower()}" for k, title in paired.SCENARIOS.items() if k != "trials"},
}
OUTPUT = transfer_results.FOLDER / "motion-results.md"


def summarize(raw):
    if raw["chosen"] != study.CHOSEN or any(tuple(r["recipe"]) != study.CASES.get(r["case"]) for r in raw["runs"]):
        raise ValueError("Unexpected motion objective")
    rows = paired.indexed(raw, protocol=study)
    scores, failures, comparisons = paired.compare(rows, study, "effect", 616, extra_metrics=control_results.after_swap)
    outcome = paired.adoption(comparisons, failures, "effect", ("tanks", "tanks_after", "wheel"))
    return {
        "fits": len(study.INITS),
        "labels": LABELS,
        "names": NAMES,
        "scores": scores,
        "failures": failures,
        "comparisons": comparisons,
        "decision": outcome,
    }


def load(path=study.SOURCE):
    return summarize(json.loads(path.read_text()))


def report(summary):
    lines = [
        "# Measuring movement caused by a command",
        "",
        f"Use the {study.CHOSEN} objective from [selection](motion-choice.md).",
        "Both trained controllers act every 80 ms with the same training data,",
        "calibration, proposal distribution and number of updates. Each change",
        "subtracts the comparison from the model with the extra motion loss.",
        "[Protocol](motion-protocol.md) · [Raw trials](./data/motion-check.json)",
        "",
    ]
    lines.extend(tables(summary, study, "effect", "Adopt the new objective"))
    return "\n".join(lines) + "\n"


def tables(summary, protocol, current, action):
    """Report a paired policy comparison with the same eleven bodies and four timing conditions."""
    d = summary["decision"]
    labels = summary["labels"]
    lines = [
        "## Decision",
        "",
        f"- Ordinary improvement in at least ten training pairs — {str(d['main']).lower()}",
        f"- Delayed improvement in at least ten training pairs — {str(d['delayed']).lower()}",
        f"- Consistent losses among decision checks — {', '.join(NAMES[k] for k in d['losses']) or 'none'}",
        f"- Increased ordinary failures — {', '.join(NAMES[k] for k in d['increased']) or 'none'}",
        f"- {action} — {str(d['promote']).lower()}",
        "",
        "## Reward and failures",
        "",
        "The seven-body mean excludes the tray, crane, tanks and wheel.",
        "The surprise delay begins at 10 seconds. That condition uses the",
        "last ten seconds of reward. Failure counts cover all 20 seconds.",
        "Zero commands have the same effect with or without added delay.",
        "",
        "| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for condition, title in paired.SCENARIOS.items():
        prefix = "" if condition == "trials" else condition + "_"
        fields = [condition if prefix else "main", *(prefix + k for k in ("tray", "crane", "tanks", "wheel"))]
        for key, label in labels.items():
            if condition not in protocol.conditions(key):
                continue
            cells = [f"{summary['scores'][key][k]:+.4f}" for k in fields]
            cells.extend(str(summary["failures"][key][prefix + k]) for k in transfer_check.FAILURES)
            lines.append("| " + title + " | " + label + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Fits count positive changes per training run. Wins count paired visits.",
        "The intervals resample complete fits 20,000 times and are descriptive.",
        "The effect of a surprise subtracts the matching unchanged second half.",
        "Tank targets swap halfway through all trials. The separate score after",
        "the swap and the other goal and motor tests use ordinary timing.",
    ]
    for key, metrics in summary["comparisons"].items():
        lines += [
            "",
            f"## {labels[current]} against {labels[key].lower()}",
            "",
            "| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k, r in metrics.items():
            lines.append(
                f"| {NAMES[k]} | {summary['scores'][current][k]:+.4f} | {summary['scores'][key][k]:+.4f} | "
                f"{r['gain']:+.4f} | [{r['low']:+.4f}, {r['high']:+.4f}] | {r['wins']}/{r['n']} | {r['positive']}/12 |"
            )
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report(load())
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the motion report")
    else:
        OUTPUT.write_text(content)
    print(content)
