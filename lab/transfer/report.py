"""Summarize paired pilot trials. Keep decisions and interpretation in README.md."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

SCENARIOS = {"arm": "Jointed arm", "delayed_arm": "Arm with 100 ms delay", "raw_drone": "Raw two-rotor drone"}
LABELS = {
    "neutral": "Neutral commands",
    "random": "Random commands",
    "scratch": "Scratch",
    "frozen": "Varied, frozen",
    "online": "Varied, learning",
    "fixed_frozen": "Fixed, frozen",
    "fixed_online": "Fixed, learning",
}


def report(data):
    runs = data["runs"]
    lines = [
        "# Transfer pilot measurements",
        "",
        f"Each of {len(runs)} initializations used {data['episodes']:,} episodes per pretraining condition.",
        "Each row averages trial measurements. Compare rewards within a single scenario.",
        "The first five seconds are the primary test. Higher rewards and lower errors are better.",
        "See the [protocol](protocol.md), [paired trials](pilot.json) and [interpretation](README.md).",
    ]
    for name, title in SCENARIOS.items():
        groups = [[t for t in run["trials"] if t["scenario"] == name] for run in runs]
        trials = [t for group in groups for t in group]
        lines += [
            "",
            f"## {title}",
            "",
            f"{len(trials)} paired trials. Rewards range from −1 to +1. Crashes are per trial.",
            "",
            "| Condition | First 5 s | All 20 s | Last 10 s | Crashes |",
            "|---|---:|---:|---:|---:|",
        ]
        rows = {key: [t["conditions"][key] for t in trials] for key in LABELS}
        for key, label in LABELS.items():
            scores = [mean(row[k] for row in rows[key]) for k in ("early_reward", "reward", "late_reward", "crashes")]
            lines.append(f"| {label} | {scores[0]:+.3f} | {scores[1]:+.3f} | {scores[2]:+.3f} | {scores[3]:.2f} |")

        lines += [
            "",
            "Early reward differences subtract the named comparison from varied pretraining with learning.",
            "The last column keeps training initializations separate, in seed order.",
            "",
            "| Comparison | Wins | Ties | Losses | Mean difference | By initialization |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for key in ("scratch", "frozen", "fixed_online", "neutral"):
            margins = []
            for group in groups:
                pairs = [t["conditions"] for t in group]
                margins.append([p["online"]["early_reward"] - p[key]["early_reward"] for p in pairs])
            series = [x for group in margins for x in group]
            wins, ties, losses = sum(x > 0 for x in series), series.count(0), sum(x < 0 for x in series)
            separate = ", ".join(f"{mean(part):+.3f}" for part in margins)
            lines.append(f"| {LABELS[key]} | {wins} | {ties} | {losses} | {mean(series):+.3f} | {separate} |")

        lines += [
            "",
            "Prediction and motor-effect errors use the common action replay. Hits count trials",
            "with a two-second block beating a zero motor-effect forecast. Time is the median",
            "end of the first such block among hits. Source errors bracket separate control trials.",
            "Each trial pools both channels and time into one RMSE in sensor units.",
            "",
            "| Condition | Prediction | Motor effect | Hits | Time | Source before | Source after |",
            "|---|---:|---:|---:|---:|---:|---:|",
            (
                f"| No change | {mean(t['persistence_rmse'] for t in trials):.4f} | "
                f"{mean(t['no_effect_rmse'] for t in trials):.4f} | — | — | — | — |"
            ),
        ]
        for key, label in LABELS.items():
            if "prediction_rmse" not in rows[key][0]:
                continue
            hits = [r["first_block_end_s"] for r in rows[key] if r["first_block_end_s"] is not None]
            time = f"{median(hits):g} s" if hits else "—"
            pred, effect, before, after = (
                mean(r[k] for r in rows[key])
                for k in ("prediction_rmse", "effect_rmse", "source_before", "source_after")
            )
            lines.append(f"| {label} | {pred:.4f} | {effect:.4f} | {len(hits)} | {time} | {before:.4f} | {after:.4f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    print(report(json.loads(args.input.read_text())), end="")
