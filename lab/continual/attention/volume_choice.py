"""Audit the matched training-volume study and separate nomination from the diversity test."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from .. import selection, transfer_results
from ..data import SHAPES
from . import choice, motion, physics_choice, scale, scale_data, trust, volume
from .scale_choice import changes, detail, table

OUTPUT = trust.FOLDER / "volume.md"
BASES = {f"base-{model}": ("base", model) for model in volume.MODELS}
CASES = {**BASES, **volume.CASES}
MATCHES = {case: "base-" + model for case, (_, model) in volume.CASES.items()}
NAMES = {
    **{k: choice.NAMES[k] for k in trust.REFERENCE},
    **{k: f"{recipe.capitalize()}, {model.replace('-', ' ')}" for k, (recipe, model) in CASES.items()},
}
PARAMETERS = {k: scale.dimensions(model)[2] for k, (_, model) in CASES.items()}


def data_hashes(init):
    """Regenerate the layout-major 8-block prefix and 64-block sample one layout at a time."""
    prefix, full = hashlib.sha256(), hashlib.sha256()
    for layout in range(len(SHAPES)):
        for a in scale_data.dataset(init, layout, 64):
            if len(a) != 64 * scale_data.PAIRS:
                raise ValueError("Unexpected expanded sample size")
            prefix.update(a[: 8 * scale_data.PAIRS])
            full.update(a)
    return prefix.hexdigest(), full.hexdigest()


def validate(raw, times, folder=None, controls=scale.OUTPUT):
    """Pair the 72 new fits with the 36 archived controls and return their combined records."""
    records = {**raw, "times": times}
    physics_choice.check_records(records, volume.settings(), volume.KEYS, volume.CASES)
    refs = physics_choice.scale_references()
    baseline = {k: [] for k in ("training", "times", "runs")}
    for (case, (_, model)), init in product(BASES.items(), selection.INITS):
        for key, rows in baseline.items():
            original = model + "/adaptive" if key == "runs" else model
            rows.append({**refs[key][original, init], "case": case})
        if folder is not None:
            path = motion.checkpoint(controls, model, init)
            scale.verify_row(refs["training"][model, init], init, model, path)
            physics_choice.verify_local(
                path, model, baseline["training"][-1], baseline["times"][-1], baseline["runs"][-1]
            )

    previous = {r["sha256"] for r in refs["training"].values()}
    expanded = {}
    for (case, init), fit, timing, visits in zip(volume.KEYS, raw["training"], times, raw["runs"], strict=True):
        recipe, model = volume.CASES[case]
        path = volume.checkpoint(folder, case, init) if folder is not None else None
        volume.verify_row(fit, init, case, path)
        prefix = refs["training"][model, init]["data"]
        if fit["prefix"] != prefix or (recipe == "repeat" and fit["data"] != prefix):
            raise ValueError("Samples do not match the earlier eight blocks")
        if recipe == "expand" and fit["data"] != expanded.setdefault(init, fit["data"]):
            raise ValueError("Different expanded inputs for matched predictors")
        if fit["sha256"] in previous:
            raise ValueError("Reused an earlier training file")
        if any(timing[k] != refs["times"][model, init][k] for k in ("device", "torch", "cuda")):
            raise ValueError("Training hardware or software changed")
        if path is not None:
            physics_choice.verify_local(path, model, fit, timing, visits)
    original_data = {r["data"] for r in refs["training"].values()}
    if len(set(expanded.values())) != len(selection.INITS) or original_data.intersection(expanded.values()):
        raise ValueError("Repeated expanded sample across seeds or budgets")
    if folder is not None:
        for i in selection.INITS:
            if data_hashes(i) != (refs["training"][volume.MODELS[0], i]["data"], expanded[i]):
                raise ValueError("The regenerated prefix or full training sample differs")
    return {k: rows + records[k] for k, rows in baseline.items()}


def choose(rows):
    return physics_choice.choose(rows, MATCHES)


def summarize(raw, times=None, folder=None, controls=scale.OUTPUT):
    if times is None:
        times = json.loads(volume.TIMES.read_text())
    records = validate(raw, times, folder, controls)
    return physics_choice.comparisons(records["runs"], CASES, MATCHES)


def diversity(values):
    """A claim about diversity compares equal batch sizes and is separate from nomination."""
    return {model: choice.compare(values, "expand-" + model, "repeat-" + model) for model in volume.MODELS}


def _effects(values):
    direct = diversity(values)
    checks = sum(physics_choice.passed(d) for d in direct.values())
    lines = [
        "## Did more distinct worlds help at equal batch size?",
        "",
        f"**{checks} of {len(direct)} models** passed the separate diversity check.",
        "Subtract Repeat from Expand. Both used batches of 2,048 and processed",
        "16,777,216 fork pairs. Each new world replaces repeat exposures and",
        "also changes the shuffle. A pass requires higher means, at least",
        "four of six paired wins at each timing and a positive combined gain",
        "after dropping any one body. This comparison cannot nominate a model.",
        "",
        "| Predictor | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Pass |",
        "| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    goals = [
        "| Predictor | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    keys = ("center", "ring", "feedback", "reversal", "moving", "moving_benefit")
    for model, d in direct.items():
        name = model.replace("-", " ").capitalize()
        lines.append(
            table(
                name,
                *changes(d),
                f"{d['minimum']:+.5f}",
                transfer_results.NAMES[d["omit"]],
                "Yes" if physics_choice.passed(d) else "No",
            )
        )
        a, b = values["expand-" + model], values["repeat-" + model]
        goals.append(table(name, *(f"{(a[k] - b[k]).mean():+.5f}" for k in keys)))
    lines += [
        "",
        "These changes in the last ten seconds use ordinary motors. Benefit",
        "compares the same task under its own feedback and center feedback.",
        "",
        *goals,
    ]
    return lines


def _costs(records):
    lines = [
        "| Recipe and model | Weights | Setup s | Train s | Peak MiB | First loss | Final loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in CASES:
        fits = [r for r in records["training"] if r["case"] == case]
        times = [r for r in records["times"] if r["case"] == case]
        lines.append(
            table(
                NAMES[case],
                f"{PARAMETERS[case]:,}",
                *(f"{np.median([r[k] for r in times]):.3f}" for k in ("setup_s", "train_s")),
                f"{max(r['peak_bytes'] for r in times) / 2**20:.1f}",
                *(f"{np.mean([r['losses'][j] for r in fits]):.6f}" for j in (0, -1)),
            )
        )
    device = records["times"][0]
    return detail(
        "GPU costs and training loss",
        [
            f"Measured on {device['device']} with PyTorch {device['torch']} and CUDA {device['cuda']}.",
            "Seconds are medians, memory is the maximum peak allocation and",
            "losses average the first and final 1,024 updates across six fits.",
            "Loss is measured on the examples in training and cannot determine",
            "the controller's reward on another mechanism.",
            "",
            *lines,
        ],
    )


def report(raw, times, folder=None, controls=scale.OUTPUT):
    records = validate(raw, times, folder, controls)
    values, rows, candidate = physics_choice.comparisons(records["runs"], CASES, MATCHES)
    lines = [
        "# Do more worlds help more than repeated practice?",
        "",
        f"**Nominate {NAMES[candidate]} for independent testing.**"
        if candidate
        else "**Keep the existing method.** No recipe passed all three comparisons.",
        "The [rule](volume-protocol.md) was fixed at `51224b4` after partial",
        "results from the earlier study and before the larger batches ran.",
        "The same development seeds 340–345 and starts 44000–44023 have",
        "informed many decisions. A nomination requires an independent test.",
        "This screen cannot choose a live checkpoint or establish transfer to new bodies.",
    ]
    if candidate:
        lines += [
            "",
            "| Nominee minus reference | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum |",
            "| --- | ---: | ---: | --- | --- | --- | ---: |",
            *(table(NAMES[k], *changes(d), f"{d['minimum']:+.5f}") for k, d in rows[candidate].items()),
        ]
    lines += [
        "",
        "All GPU fits use Adaptive 8/16, the same two-step planner and 8,192",
        "updates. Each new fit uses the same eight blocks of simulated examples",
        "as its [GPU control](scale.md), either as its full dataset or as the",
        "first eighth of each layout. All models in each setting use the same",
        "data for a given seed. The two CPU controls use the [original fits](memory.md).",
        "",
        "| Setting | Unique visits | Batch pairs | Passes | Pairs processed |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| Base | 32,768 | 256 | 8 | 2,097,152 |",
        "| Repeat | 32,768 | 2,048 | 64 | 16,777,216 |",
        "| Expand | 262,144 | 2,048 | 8 | 16,777,216 |",
        "",
        "Repeat versus Base changes both batch size and total practice. Only",
        "Expand versus Repeat keeps both fixed. Equal example counts need",
        "not imply equal training times.",
        "",
        "Each mean weights seven bodies equally with four starts per fit and",
        "body at each timing. Each visit uses 250 decisions and 5,000 proposals",
        "over 20 seconds. Higher reward is better. Fits count wins out of six",
        "with ordinary motors and with 40 ms delay. Failure triples count planar",
        "crashes, cart falls and quad crashes. A positive failure change is worse.",
        "",
        *_effects(values),
        "",
        *physics_choice.selection_tables(rows, MATCHES, NAMES, "with batches of 256"),
        "",
        *physics_choice.score_tables(values, records["times"], NAMES),
        *_costs(records),
        "",
        "[Training and visits](./data/volume.json) · [Timings](./data/volume-times.json) ·",
        "[Training code](../../lab/continual/attention/volume.py) ·",
        "[Validation and selection](../../lab/continual/attention/volume_choice.py)",
        "",
        "Regenerate with `.venv/bin/python -m lab.continual.attention.volume_choice`.",
        "Use `--check` to compare with the saved report. For local weights and",
        "regenerated data also add `--verify lab/.cache/r7/volume` and",
        "`--controls lab/.cache/r7/scale`. These checks use no training or control visits.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path, help="Verify local weights, records and regenerated data")
    parser.add_argument("--controls", type=Path, default=scale.OUTPUT, help="Earlier scaling checkpoints")
    args = parser.parse_args()
    saved = json.loads(volume.SOURCE.read_text())
    timings = json.loads(volume.TIMES.read_text())
    content = report(saved, timings, args.verify, args.controls)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the volume report")
    else:
        OUTPUT.write_text(content)
    print(content.splitlines()[2])
