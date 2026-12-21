"""Report uncertainty over paired starting conditions for the two fixed live models."""

import argparse
import json

import numpy as np

from . import checkpoint_trials as trial
from . import control_results, screen, transfer_check, transfer_results
from .command_interval import DURATION

OUTPUT = trial.SOURCE.parents[1] / "checkpoints.md"


def summarize(data):
    if (
        data["seeds"] != list(trial.SEEDS)
        or tuple(data["bodies"]) != trial.BODIES
        or tuple(data["conditions"]) != trial.CONDITIONS
        or data["cases"] != json.loads(json.dumps(trial.CASES))
        or [r["seed"] for r in data["runs"]] != list(trial.SEEDS)
    ):
        raise ValueError("Invalid checkpoint protocol")
    draws = np.random.default_rng(614).integers(len(trial.SEEDS), size=(20000, len(trial.SEEDS)))
    outcomes = {}
    for condition in trial.CONDITIONS:
        scores, failures = {}, {}
        for case, (_, (_, ticks, _, _)) in trial.CASES.items():
            batch = [r[case][condition] for r in data["runs"]]
            for seed, visits in zip(trial.SEEDS, batch, strict=True):
                transfer_results.validate_visits(visits, [seed], bodies=trial.BODIES)
                if any(t["decisions"] * ticks != DURATION or t["proposals"] != 5000 for t in visits):
                    raise ValueError("Unequal checkpoint budget")
            values = np.array([[t["mean"] for t in visits] for visits in batch])
            by_body = {n: values[:, i : i + 1] for i, n in enumerate(trial.BODIES)}
            late = np.array([[t["late"] for t in visits if t["body"] == "tanks"] for visits in batch])
            scores[case] = {"main": np.hstack([by_body[k] for k in screen.BODIES]), **by_body, "tanks_after": late}
            failures[case] = {
                k: sum(t["crashes"] for visits in batch for t in visits if t["body"] == k)
                for k in transfer_check.FAILURES
            }
        rows = {}
        for key, a in scores["candidate"].items():
            b = scores["immediate"][key]
            change = transfer_results.paired(a, b, draws, inits=trial.SEEDS)
            rows[key] = {
                "new": float(a.mean()),
                "old": float(b.mean()),
                **{k: change[k] for k in ("gain", "low", "high", "wins", "n", "positive")},
            }
        outcomes[condition] = {"scores": rows, "failures": failures}
    return outcomes


def report(summary):
    lines = [
        "# What will I see with the two live files?",
        "",
        "These tables compare the exact 80 ms and 100 ms model files from",
        "[the viewer](../round-5/live.md) over 96 fresh starts. The [plan](checkpoints-protocol.md)",
        "was committed at `1bf150e`. We fixed each checkpoint before measuring",
        "these results. Each body gets the same 96 seeds. The seven-body average",
        "excludes the tray, crane and tanks.",
        "",
        "Across the seven bodies the ordinary comparison was inconclusive.",
        "The 80 ms model improved the cart and tracker but gave up more",
        "on the rover than it gained on those tasks combined. With extra",
        "delay it had a clear average advantage. It had fewer crashes",
        "and falls in all three categories under both conditions.",
        "",
        "This diagnostic estimates uncertainty from the starting conditions",
        "for **one pair of trained files**. The [training comparison](control.md)",
        "uses 12 separate fits. Its intervals include variation between fits.",
        "Here we use 20,000 resamples of the 96 complete starts. Each start",
        "keeps all bodies together. Wins count paired visits with higher reward.",
        "Scores cover 20 seconds except for the tank result after the swap.",
        "",
        "[Raw visits](./data/checkpoint-trials.json) · [Evaluation](../../lab/continual/checkpoint_trials.py) ·",
        "[Analysis](../../lab/continual/checkpoint_results.py)",
    ]
    for condition, block in summary.items():
        name = "Ordinary motors" if condition == "trials" else "40 ms of additional motor delay"
        url = "http://127.0.0.1:8770/live.html?body=tanks&model=candidate&reference=immediate&seed=58000&stop=1"
        if condition == "delayed":
            url += "&delay=40"
        lines += [
            "",
            f"## {name}",
            "",
            f"[Watch the first tank visit]({url})",
            "",
            "| Measure | New 80 ms | Previous 100 ms | Change | 95% interval | Paired wins |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for k, r in block["scores"].items():
            lines.append(
                f"| {control_results.NAMES[k]} | {r['new']:+.4f} | {r['old']:+.4f} | {r['gain']:+.4f} | "
                f"[{r['low']:+.4f}, {r['high']:+.4f}] | {r['wins']}/{r['n']} |"
            )
        lines += ["", "| Event | New 80 ms | Previous 100 ms | Change |", "| --- | ---: | ---: | ---: |"]
        for k, label in zip(transfer_check.FAILURES, ("Planar crashes", "Cart falls", "Quad crashes"), strict=True):
            a, b = (block["failures"][m][k] for m in trial.CASES)
            lines.append(f"| {label} | {a} | {b} | {a - b:+d} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report(summarize(json.loads(trial.SOURCE.read_text())))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the checkpoint report first")
    else:
        OUTPUT.write_text(content)
    print(content)
