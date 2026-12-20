"""Show what changed for the same seeds, at the same duration, on a shared scale.

    uv run python research/tools/paired.py reflex2 reflex2-tumble --lives pilot,course
    uv run python research/tools/paired.py senses-steady-6seeds eyes-6seeds --seeds 3,4,5

Subsetting chooses rows after scoring. It preserves the scale of the full
cohort in the two files. No probability of generalization is inferred.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"


def paired(before, after, lives=None, seeds=None, metric="final"):
    for key in ("seeds", "scale"):
        if before[key] != after[key]:
            raise ValueError(f"Different {key}. Rerun both brains with the same seeds and duration.")
    if before.get("world_stamp") and after.get("world_stamp") and before["world_stamp"] != after["world_stamp"]:
        raise ValueError("The simulation source changed between runs. Check and repeat both.")
    cohort = before["seeds"]
    if len(set(cohort)) != len(cohort):
        raise ValueError("A seed is repeated in the saved cohort.")
    if seeds is None:
        seeds = cohort
    if not seeds or not set(seeds) <= set(cohort) or len(set(seeds)) != len(seeds):
        raise ValueError("Supply unique seeds present in both runs.")
    indices = [cohort.index(seed) for seed in seeds]
    if lives is None:
        lives = [name for name, row in before["lives"].items()
                 if name in after["lives"] and not name.startswith("exam_") and metric in (row["metrics"] or {})]
    if not lives:
        raise ValueError(f"No common public lives with {metric!r}.")
    rows = {}
    for name in lives:
        values = []
        windows = set()
        for result in (before, after):
            if name not in result["lives"]:
                raise ValueError(f"{result['brain']} lacks {name}.")
            life = result["lives"][name]
            if life.get("errors") or life.get("faults") or not life["metrics"]:
                raise ValueError(f"{result['brain']} has errors or invalid commands in {name}.")
            if len(life.get("per_seed") or []) != len(cohort):
                raise ValueError(f"{result['brain']} lacks individual measurements in {name}.")
            if metric.endswith("kept"):
                windows.add(metric[:-4] + "held" in life["metrics"])
            selected = [life["per_seed"][i].get(metric) for i in indices]
            if any(value is None or not math.isfinite(value) for value in selected):
                raise ValueError(f"{result['brain']} lacks finite {metric} in {name}.")
            values.append(selected)
        if len(windows) > 1:
            raise ValueError(f"Different memory windows in {name}.")
        left, right = values
        delta = [y - x for x, y in zip(left, right, strict=True)]
        rows[name] = dict(before=mean(left), after=mean(right), change=mean(delta), deltas=delta)
    return rows


def table(before, after, lives=None, seeds=None, metric="final"):
    rows = paired(before, after, lives, seeds, metric)
    labels = seeds if seeds is not None else before["seeds"]
    text = [
        f"Mean per-seed `{metric}` on seeds {', '.join(map(str, labels))}. "
        f"Reference seeds {', '.join(map(str, before['seeds']))}. Duration ×{before['scale']:g}.",
        "",
        f"| Life | `{before['brain']}` | `{after['brain']}` | Change | " +
        " | ".join(f"Δ seed {seed}" for seed in labels) + " |",
        "|---|" + "---:|" * (3 + len(labels)),
    ]
    for name, row in rows.items():
        numbers = [row["before"], row["after"], row["change"], *row["deltas"]]
        text.append(f"| `{name}` | " + " | ".join(f"{x:+.3f}" for x in numbers) + " |")
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--lives", help="comma-separated names, default common public lives with this metric")
    parser.add_argument("--metric", default="final")
    parser.add_argument("--seeds", help="comma-separated subset of the shared seeds")
    args = parser.parse_args()
    try:
        before, after = (json.loads((RESULTS / f"{name}.json").read_text()) for name in (args.before, args.after))
        seeds = list(map(int, args.seeds.split(","))) if args.seeds else None
        print(table(before, after, args.lives.split(",") if args.lives else None, seeds, args.metric))
    except (OSError, ValueError) as problem:
        parser.error(str(problem))


if __name__ == "__main__":
    main()
