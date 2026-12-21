"""Pick one exact GPU-trained controller per seed using only the scaling development archive."""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import file_trials, latency_selection, selection
from . import checkpoints, motion, scale, scale_choice, screen, trust
from .scale_choice import counts, table

OUTPUT = trust.FOLDER / "gpu-shortlist.md"


def priority(row, reference, safety, *, average_gain):
    """The two stages use different failure controls and a different third tie break."""
    gain = row["mean"] - reference["mean"]
    extra = np.count_nonzero(row["failures"][0] > safety["failures"][0])
    combined = gain.mean() if average_gain else row["mean"].mean()
    return -min(gain), extra, -combined, row["parameters"]


def rank(rows, init):
    anchor = rows[init, "adaptive"]
    return sorted(
        ((init, case) for case in scale.COMBINATIONS),
        key=lambda k: (*priority(rows[k], anchor, anchor, average_gain=True), k[1]),
    )


def summarize(raw):
    """Include both replay controls. The recipe nomination is irrelevant to exact-file selection."""
    values = scale_choice.summarize(raw)[0]
    cpu = json.loads(screen.SOURCE.read_text())["runs"]
    controls = [r for r in cpu if r["case"] == "adaptive"]
    rows = {}
    for run in [*raw["runs"], *controls]:
        init, case = run["init"], run["case"]
        index = selection.INITS.index(init)
        means = np.array([values[case][k][index] for k in ("main", "delayed")])
        # Failure totals in the recipe study aggregate six fits. We need this fit alone.
        failures = np.array(
            [
                [sum(t["crashes"] for t in run[timing] if t["body"] == body) for body in checkpoints.FAILURES]
                for timing in checkpoints.TIMINGS
            ]
        )
        if case == "adaptive":
            digest, size = run["source"], run["parameters"]
        else:
            digest, size = run["sha256"], scale.dimensions(scale.COMBINATIONS[case][0])[2]
        rows[init, case] = {"mean": means, "failures": failures, "sha256": digest, "parameters": size}
    chosen = tuple(rank(rows, init)[0] for init in selection.INITS)
    return rows, chosen


def verify(rows, chosen, folder):
    for i, k in chosen:
        case, _ = scale.COMBINATIONS[k]
        path = motion.checkpoint(folder, case, i)
        if file_trials.fingerprint(path) != rows[i, k]["sha256"]:
            raise ValueError(f"Different weights for {i} {k}")


def report(rows, chosen):
    lines = [
        "# Which six exact files will share the next starts?",
        "",
        "**One exploratory choice per training seed.** The [file protocol](gpu-files-protocol.md)",
        "was locked at `ce54533` after partial development results were visible.",
        "It compares all 108 GPU files under both feedback rules, including the",
        "two original replays. The [training recipe decision](scale.md) is separate.",
        "",
        "Each row uses four starts for each of seven bodies. Compare a file only",
        "to the double-precision Adaptive 8/16 controller trained with the same",
        "seed, which saw those same starts. Higher scores are better. The smaller",
        "gain is the lower of the two differences at ordinary and 40 ms motor delay.",
        "",
        "| Fit | Chosen controller | Weights | Ordinary | 40 ms | Ordinary gain | 40 ms gain | Smaller gain |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in chosen:
        init, case = key
        row = rows[key]
        gain = row["mean"] - rows[init, "adaptive"]["mean"]
        lines.append(
            table(
                init,
                scale_choice.NAMES[case],
                f"{row['parameters']:,}",
                *(f"{x:+.5f}" for x in (*row["mean"], *gain, min(gain))),
            )
        )
    lines += [
        "",
        "## Frozen identities",
        "",
        "The full case key includes the feedback rule. That rule is applied",
        "when loading the file and cannot be recovered from the weights alone.",
        "",
        "| Fit | Case and rule | SHA-256 of the trained file |",
        "| ---: | --- | --- |",
    ]
    lines.extend(table(i, f"`{k}`", f"`{rows[i, k]['sha256']}`") for i, k in chosen)
    lines += [
        "",
        "## All 216 options on their own development starts",
        "",
        "Maximize the smaller gain. Break ties by fewer kinds of increased",
        "ordinary failures relative to that seed's Adaptive control, higher average",
        "gain, fewer weights and case key. All comparisons use unrounded scores.",
        "Counts list planar drone crashes, cart falls and quadcopter crashes.",
        "The first row in each group gives the CPU reference. Only GPU rows compete.",
    ]
    for i in selection.INITS:
        draws = latency_selection.seeds(i)
        anchor = rows[i, "adaptive"]
        group = [
            "| Controller | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |",
            "| --- | ---: | ---: | ---: | --- | --- |",
        ]
        for key in ((i, "adaptive"), *rank(rows, i)):
            row = rows[key]
            margin = min(row["mean"] - anchor["mean"])
            group.append(
                table(
                    scale_choice.NAMES[key[1]],
                    *(f"{x:+.5f}" for x in row["mean"]),
                    f"{margin:+.5f}",
                    *(counts(x) for x in row["failures"]),
                )
            )
        lines.extend(scale_choice.detail(f"Fit {i} on starts {draws[0]}–{draws[-1]}", group))
    lines += [
        "",
        "These six files need the same 16 starts against Adaptive 341 and the",
        "live default 460 before we can choose a single challenger. Four other",
        "mechanisms and all confirmation scores are excluded from this ranking.",
        "",
        "[GPU visits](./data/scale.json) · [CPU references](./data/memory.json) ·",
        "[Ranking code](../../lab/continual/attention/gpu_files_shortlist.py)",
        "",
        "Check with `.venv/bin/python -m lab.continual.attention.gpu_files_shortlist --check`.",
        "Add `--verify lab/.cache/r7/scale` to verify the six model files.",
    ]
    return "\n".join(lines) + "\n"


def checked():
    rows, chosen = summarize(json.loads(scale.SOURCE.read_text()))
    if OUTPUT.read_text() != report(rows, chosen):
        raise ValueError("The archived shortlist no longer agrees with the development data")
    return rows, chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path, help="Compare selected controller digests in DIR")
    args = parser.parse_args()
    if args.check:
        result, keys = checked()
    else:
        result, keys = summarize(json.loads(scale.SOURCE.read_text()))
    if args.verify:
        verify(result, keys, args.verify)
    if not args.check:
        OUTPUT.write_text(report(result, keys))
    print(keys)
