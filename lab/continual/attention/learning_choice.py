"""Audit changed optimization and alternate reward streams with identical movement data."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from . import choice, learning, motion, physics_choice, scale, trust
from .scale_choice import changes, detail, table

LABELS = {
    "base": "Original training",
    "root": "Square root of ratio",
    "inverse": "Full ratio",
    "opposite-labels": "Opposite labels",
    "opposite-contrast": "Opposite contrast",
    "source-labels": "New source labels",
    "source-contrast": "New source contrast",
}
TITLES = {
    "width": "Do smaller steps help wide networks?",
    "twins": "Can different goals for the same motion improve control?",
}


def names(name):
    return {
        **{k: choice.NAMES[k] for k in trust.REFERENCE},
        **{k: LABELS[v] + ", " + model.replace("-", " ") for k, (v, model) in learning.CASES[name].items()},
    }


def validate(name, raw, folder=None, controls=scale.OUTPUT):
    cases, keys = learning.CASES[name], learning.keys(name)
    physics_choice.check_records(raw, learning.settings(name), keys, cases)
    refs = physics_choice.scale_references()
    samples = {}
    for (case, init), fit, timing, visits in zip(keys, raw["training"], raw["times"], raw["runs"], strict=True):
        variant, model = cases[case]
        if variant == "base":
            for field, row in (("training", fit), ("times", timing), ("runs", visits)):
                key = model + "/adaptive" if field == "runs" else model
                if refs[field][key, init] != {**row, "case": key}:
                    raise ValueError(f"Different baseline {field} for {case} {init}")
        ident = (init, learning.source(variant))
        learning.verify(fit, variant, refs["training"][model, init]["data"], samples.setdefault(ident, fit["data"]))
        if folder is not None:
            directory, _ = learning.location(name, case, folder, controls)
            path = motion.checkpoint(directory, model, init)
            physics_choice.verify_local(path, model, fit, timing, visits)
            scale.verify_row({**fit, "case": model}, init, model, path)
    if len(set(samples.values())) != len(samples):
        raise ValueError("Repeated data between seeds or goal variants")
    if folder is not None:
        for (init, stream), expected in samples.items():
            arrays, hashes = learning.prepare(init, stream)
            del arrays
            if hashes[8] != expected or hashes.get("original", hashes[8]) != samples[init, "original"]:
                raise ValueError("Could not regenerate labeled simulations")


def summarize(raw, name, folder=None, controls=scale.OUTPUT):
    validate(name, raw, folder, controls)
    return physics_choice.comparisons(raw["runs"], learning.CASES[name], learning.MATCHES[name])


def effects(name, values):
    """Report controlled comparisons within each width before pooling over model types."""
    sizes, variants = learning.GRID[name]
    matches = [(v, "base") for v in variants[1:]]
    if name == "twins":
        matches.extend((v, v.replace("contrast", "labels")) for v in variants if v.endswith("contrast"))
    for (variant, control), size in product(matches, sizes):
        for mode in scale.MODES:
            key = f"{variant}-{size}-{mode}"
            ref = f"{control}-{size}-{mode}"
            yield variant, control, size, key, ref, choice.compare(values, key, ref)


def effect_table(name, values):
    lines = [
        "## Did the change work across movement models?",
        "",
        "Each row averages the three movement models before counting positive",
        "changes among six matched training seeds. Both counts model types whose",
        "two mean scores improved. Pass also requires at least four of six wins",
        "at both timings and a positive gain after omitting any one body.",
        "These rows reuse training seeds and starts.",
        "",
        "| Change | Size | Ordinary | 40 ms | Fits | Both | Pass |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    grouped, extra = {}, []
    for v, c, size, k, ref, d in effects(name, values):
        diff = np.array([values[k][x] - values[ref][x] for x in ("main", "delayed")])
        grouped.setdefault((v, c, size), []).append((diff, physics_choice.passed(d)))
        if c != "base":
            extra.append(table(names(name)[k], *changes(d), "yes" if physics_choice.passed(d) else "no"))
    for (v, c, size), entries in grouped.items():
        diff, passed = zip(*entries, strict=True)
        a = np.stack(diff)
        means = a.mean(0)
        wins = (means > 0).sum(1)
        both = (a.mean(-1) > 0).all(1).sum()
        change = LABELS[v] + (" vs labels" if c != "base" else " vs base")
        lines.append(
            table(
                change,
                size,
                *(f"{x:+.5f}" for x in means.mean(1)),
                f"{wins[0]} / {wins[1]}",
                f"{both}/3",
                f"{sum(passed)}/3",
            )
        )
    if extra:
        lines += [
            "",
            "### Does emphasizing the difference help beyond seeing two goals?",
            "",
            "Subtract Labels from Contrast using identical pairs of reward histories.",
            "Passing this extra comparison is required to credit the changed loss.",
            "It has no role in picking the overall recipe.",
            "",
            "| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Pass |",
            "| --- | ---: | ---: | --- | --- | --- | --- |",
            *extra,
        ]
    return lines


def report(raw, name, folder=None, controls=scale.OUTPUT):
    values, rows, selected = summarize(raw, name, folder, controls)
    labels = names(name)
    matches = learning.MATCHES[name]
    lines = [
        "# " + TITLES[name],
        "",
        f"**Nominate {labels[selected]} for independent testing.**"
        if selected
        else "**Keep the existing recommendation.** No new recipe passed all three comparisons.",
        "The [registered test](learning-protocol.md) keeps the deployed controller",
        "unchanged. Each training run uses the same physical history, actions,",
        "batch order and number of updates as the matching [baseline](scale.md).",
        "All GPU models use Adaptive 8/16. Failure counts are planar crashes,",
        "cart falls and quad crashes. Fits show ordinary / 40 ms wins out of six.",
        "",
    ]
    if selected:
        d = rows[selected][matches[selected]]
        lines += [
            f"The selected recipe changed ordinary reward by {d['ordinary']:+.5f} and",
            f"delayed reward by {d['delayed']:+.5f} relative to the same GPU model",
            "trained as before. These six development fits helped choose it.",
            "",
        ]
    if name == "width":
        lines += [
            "The multipliers scale each Adam step after moment normalization.",
            "Only the shared hidden matrix, movement readout and retrieval output",
            "change. The ratio is the small layer's input count divided by this",
            "layer's input count. See the [first-step measurements](width-evidence.md).",
        ]
    else:
        lines += [
            "The [alternate labels](reward-evidence.md) reverse a hidden target or",
            "change which readings matter. The [contrast loss](decision-evidence.md)",
            "emphasizes how changing that objective changes which command helps.",
            "Both labels are available only during pretraining.",
        ]
    lines += [
        "",
        *effect_table(name, values),
        "",
        *physics_choice.selection_tables(rows, matches, labels, "with original training"),
        "",
        *physics_choice.score_tables(values, raw["times"], labels),
    ]
    costs = [
        "| Setting | Weights | Peak MiB | Setup s | Training s | Final loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in learning.CASES[name]:
        fits = [r for r in raw["training"] if r["case"] == key]
        times = [r for r in raw["times"] if r["case"] == key]
        costs.append(
            table(
                labels[key],
                f"{fits[0]['parameters']:,}",
                f"{max(t['peak_bytes'] for t in times) / 2**20:.1f}",
                *(f"{np.median([t[k] for t in times]):.3f}" for k in ("setup_s", "train_s")),
                f"{np.mean([f['losses'][-1] for f in fits]):.6f}",
            )
        )
    lines += detail("Training cost and loss, which changes definition with the objective", costs)
    lines += [
        "",
        f"[Data and fingerprints](./data/{name}.json) · [Training](../../lab/continual/attention/learning.py) ·",
        "[Analysis](../../lab/continual/attention/learning_choice.py) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=learning.GRID)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--controls", type=Path, default=scale.OUTPUT)
    args = parser.parse_args()
    content = report(json.loads(learning.SOURCES[args.study].read_text()), args.study, args.verify, args.controls)
    path = trust.FOLDER / (args.study + ".md")
    if args.check:
        if path.read_text() != content:
            raise SystemExit("Regenerate " + path.name)
    else:
        path.write_text(content)
    print(content.splitlines()[2])
