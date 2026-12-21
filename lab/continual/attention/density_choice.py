"""Audit sensor-count training and distinguish nomination from matched diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import selection, transfer_results
from . import choice, density, physics_choice, scale, trust
from .scale_choice import changes, detail, table

OUTPUT = trust.FOLDER / "density.md"
RULES = {"sqrt": "square root", "mean": "mean", "scalar": "one power", "features": "24 powers"}
NAMES = {
    **{k: choice.NAMES[k] for k in trust.REFERENCE},
    **{k: f"{layout.capitalize()}, {RULES[rule]}, {mode}" for k, (layout, rule, mode) in density.CASES.items()},
}
PARAMETERS = density.PARAMETERS
MODELS = {k: (layout, "small-" + mode) for k, (layout, _, mode) in density.CASES.items()}
MATCHES = {k: f"standard-sqrt-{mode}" for k, (_, _, mode) in density.CASES.items() if not density.baseline(k)}
# Change one factor at a time. Neither diagnostic participates in selection.
NORMALIZATION = {k: f"{layout}-sqrt-{mode}" for k, (layout, rule, mode) in density.CASES.items() if rule != "sqrt"}
EXPANSION = {k: f"standard-{rule}-{mode}" for k, (layout, rule, mode) in density.CASES.items() if layout == "expanded"}


def validate(raw, folder=None, controls=scale.OUTPUT):
    physics_choice.check_records(raw, density.settings(), density.KEYS, MODELS, parameters=PARAMETERS)
    refs = physics_choice.scale_references()
    files = {r["sha256"] for r in refs["training"].values()}
    original = {r["data"] for r in refs["training"].values()}
    samples = {}
    for (case, init), fit, timing, visits in zip(density.KEYS, raw["training"], raw["times"], raw["runs"], strict=True):
        layout, model = MODELS[case]
        density.verify_row(fit, init, case)
        if case not in MATCHES:
            for field, row in (("training", fit), ("times", timing), ("runs", visits)):
                key = model + "/adaptive" if field == "runs" else model
                expected = {**refs[field][key, init], "case": case}
                if field == "training":
                    expected["powers"] = [0.5]
                if row != expected:
                    raise ValueError(f"Different control {field} for {case} {init}")
        elif fit["sha256"] in files:
            raise ValueError("New setting reused earlier weights")
        if samples.setdefault((layout, init), fit["data"]) != fit["data"]:
            raise ValueError("Unmatched data within a sensor layout and seed")
        if layout == "expanded" and fit["data"] in original:
            raise ValueError("Expanded inputs are an earlier training sample")
    if len(set(samples.values())) != len(samples):
        raise ValueError("Repeated inputs across seeds or sensor sets")
    if folder is not None:
        density.verify_files(folder, controls, raw)


def choose(rows):
    return physics_choice.choose(rows, MATCHES)


def summarize(raw, folder=None, controls=scale.OUTPUT):
    validate(raw, folder, controls)
    return physics_choice.comparisons(raw["runs"], density.CASES, MATCHES)


def diagnostics(values, matches):
    """Compare one changed factor against a fixed movement predictor and the other factor."""
    return {k: choice.compare(values, k, ref) for k, ref in matches.items()}


def _effects(values, matches, title, explanation):
    results = diagnostics(values, matches)
    passed = sum(physics_choice.passed(d) for d in results.values())
    lines = [
        f"### {title}",
        "",
        f"**{passed} of {len(results)}** matched comparisons passed. {explanation}",
        "Each summary row averages the three movement models. Passes count",
        "the individual models that cleared the timing, pair and omission checks.",
        "",
        "| Change | Ordinary | 40 ms | Passes |",
        "| --- | ---: | ---: | ---: |",
    ]
    groups = {}
    side_by_side = [
        "| Setting | Control | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Pass |",
        "| --- | --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    for case, d in results.items():
        layout, rule, _ = density.CASES[case]
        groups.setdefault((layout, rule), []).append(d)
        side_by_side.append(
            table(
                NAMES[case],
                NAMES[matches[case]],
                *changes(d),
                f"{d['minimum']:+.5f}",
                transfer_results.NAMES[d["omit"]],
                "Yes" if physics_choice.passed(d) else "No",
            )
        )
    for (layout, rule), group in groups.items():
        lines.append(
            table(
                f"{layout.capitalize()}, {RULES[rule]}",
                *(f"{np.mean([d[k] for d in group]):+.5f}" for k in ("ordinary", "delayed")),
                f"{sum(physics_choice.passed(d) for d in group)}/{len(group)}",
            )
        )
    lines.extend(detail("Every matched model, including failures", side_by_side))
    return lines


def _powers(raw):
    first = raw["times"][0]
    lines = [
        "## What did the models learn about sensor count?",
        "",
        "The initial reward estimate sums each feature over S readings and",
        "divides by S raised to power p. Square root fixes p at 0.5. Mean",
        "fixes it at 1. Each learned power starts at 0.5. The temporary",
        "reward fit keeps its existing normalization throughout.",
        "",
        "The range covers all learned powers over six fits. Each fit column",
        "shows its single power or the average of its 24 feature powers.",
        "Features can have different roles across fits. A mean near 1 does",
        "not guarantee [invariance to exact copies](channel-density.md).",
        "",
        table("Setting", "Range", *selection.INITS),
        table("---", "---", *(["---:"] * len(selection.INITS))),
    ]
    costs = [
        f"{first['device']}, PyTorch {first['torch']} and CUDA {first['cuda']}.",
        "Setup and training seconds are medians, memory is the maximum peak",
        "allocation. Losses average the first and final 1,024 updates across fits.",
        "Extra channels change the motion targets and their contribution to loss.",
        "Training loss and power values have no vote in selection.",
        "",
        "| Setting | Weights | Setup s | Train s | Peak MiB | First loss | Final loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case, (_, rule, _) in density.CASES.items():
        fits = [r for r in raw["training"] if r["case"] == case]
        times = [r for r in raw["times"] if r["case"] == case]
        if rule in ("scalar", "features"):
            powers = np.asarray([r["powers"] for r in fits])
            lines.append(
                table(NAMES[case], f"{powers.min():.4f} to {powers.max():.4f}", *(f"{p:.4f}" for p in powers.mean(1)))
            )
        costs.append(
            table(
                NAMES[case],
                f"{PARAMETERS[case]:,}",
                *(f"{np.median([r[k] for r in times]):.3f}" for k in ("setup_s", "train_s")),
                f"{max(r['peak_bytes'] for r in times) / 2**20:.1f}",
                *(f"{np.mean([r['losses'][j] for r in fits]):.6f}" for j in (0, -1)),
            )
        )
    return lines + detail("GPU costs and training loss for all 24 settings", costs)


def report(raw, folder=None, controls=scale.OUTPUT):
    values, rows, candidate = summarize(raw, folder, controls)
    lines = [
        "# Does learning how to combine sensor readings improve control?",
        "",
        f"**Nominate {NAMES[candidate]} for independent testing.**"
        if candidate
        else "**Keep the existing recommendation.** No setting passed all three comparisons.",
        "The [rule](density-protocol.md) was fixed at `6989e0d` before training.",
        "These six training seeds (340–345) and 24 starts (44000–44023) have",
        "informed many earlier decisions. This screen cannot establish transfer",
        "to a new mechanism or select a checkpoint for the viewer.",
    ]
    if candidate:
        lines += [
            "",
            "| Nominee minus reference | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum |",
            "| --- | ---: | ---: | --- | --- | --- | ---: |",
            *(table(NAMES[k], *changes(d), f"{d['minimum']:+.5f}") for k, d in rows[candidate].items()),
        ]
        for factor, matches in (("normalization", NORMALIZATION), ("expansion", EXPANSION)):
            if candidate in matches:
                ref = matches[candidate]
                result = choice.compare(values, candidate, ref)
                outcome = "passed" if physics_choice.passed(result) else "failed"
                lines += [
                    "",
                    f"The nominee {outcome} the separate {factor} check against {NAMES[ref]}.",
                    f"Reward changed by {result['ordinary']:+.5f} ordinarily and {result['delayed']:+.5f} with 40 ms delay.",
                ]
    lines += [
        "",
        "At each seed all settings used the same 32,768 simulated visits. Each",
        "of the 126 new fits used 8,192 updates with batches of 256 command",
        "pairs. The 18 standard square-root controls match the",
        "[earlier GPU study](scale.md) in recorded weight hashes,",
        "data hashes, training traces, timing and visits. All GPU models use",
        "Adaptive 8/16. The two [CPU controls](memory.md) use the original fits.",
        "",
        "Training layouts have 1, 2, 4 and 6 sensors or 1, 2, 12 and 36.",
        "The extra readings mix existing measurements in a different way for",
        "each episode, fixed across the full path and both simulated branches.",
        "They provide no new evidence about the world. The evaluation bodies",
        "retain their own sensors, goals and motors throughout.",
        "",
        "Higher reward is better. Means weight seven bodies equally, with four",
        "starts per body, fit and timing. Each visit uses 250 decisions and",
        "5,000 proposals over 20 seconds. Fits count wins out of six at ordinary",
        "timing and with 40 ms delay. Failure triples give planar crashes, cart",
        "falls and quad crashes. A positive change in failures is worse.",
        "",
        "## Which part of the change helped?",
        "",
        "These diagnostics hold the movement architecture fixed while training",
        "the entire model again for each setting. Each pass requires",
        "higher means and at least four paired wins at both timings, plus a",
        "positive minimum gain over both timings after omitting any one body.",
        "The same paired visits contribute to several comparisons. A diagnostic",
        "pass alone cannot nominate a setting.",
        "",
        *_effects(values, NORMALIZATION, "Changing the power", "Subtract square root on the same sensor set."),
        "",
        *_effects(values, EXPANSION, "Adding correlated sensors", "Subtract the standard set under the same rule."),
        "",
        *_powers(raw),
        "",
        *physics_choice.selection_tables(rows, MATCHES, NAMES, "with standard sensors and square root"),
        "",
        *physics_choice.score_tables(values, raw["times"], NAMES),
        "",
        "[All powers, training traces, costs and visits](./data/density.json) ·",
        "[Sensor generator](../../lab/continual/attention/density_data.py) ·",
        "[Training](../../lab/continual/attention/density.py) ·",
        "[Validation and selection](../../lab/continual/attention/density_choice.py)",
        "",
        "Regenerate with `.venv/bin/python -m lab.continual.attention.density_choice`.",
        "Use `--check` to compare with this saved report. Add `--verify lab/.cache/r7/density`",
        "and `--controls lab/.cache/r7/scale` to check local files and regenerate",
        "the inputs without training or running control visits.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path, help="Verify local weights, records and regenerated data")
    parser.add_argument("--controls", type=Path, default=scale.OUTPUT, help="Earlier scaling checkpoints")
    args = parser.parse_args()
    content = report(json.loads(density.SOURCE.read_text()), args.verify, args.controls)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the sensor-count report")
    else:
        OUTPUT.write_text(content)
    print(content.splitlines()[2])
