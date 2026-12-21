"""Audit the archived dynamics experiment and apply its locked three-reference rule."""

import argparse
import json
import re
from itertools import product
from pathlib import Path

import numpy as np

from .. import latency_selection, selection, transfer_results
from . import choice, motion, physics, scale, scale_choice, screen, trust
from . import physics_study as study
from .scale_choice import changes, counts, detail, table

OUTPUT = trust.FOLDER / "physics.md"
LABELS = {
    "unchanged": "Unchanged",
    "direction": "Direction",
    "response": "Response",
    "combined": "Direction + response",
    "feedback": "Tick feedback",
    "all": "All three",
}
NAMES = {
    **{k: choice.NAMES[k] for k in trust.REFERENCE},
    **{f"{c}-{m}": f"{LABELS[c]}, {m}" for c, m in product(physics.CASES, scale.MODES)},
}
PARAMETERS = {k: scale.dimensions(model)[2] for k, (_, model) in study.CASES.items()}
MATCHES = {f"{c}-{m}": f"unchanged-{m}" for c, m in product(physics.CASES, scale.MODES) if c != "unchanged"}


def _scale_archive():
    return json.loads(scale.SOURCE.read_text()), json.loads(scale.TIMES.read_text())


def scale_references():
    """Index the earlier checkpoint, timing and visit records by original name."""
    full, times = _scale_archive()
    scale_choice.validate(full)
    scale_choice.costs(full, times)
    return {
        field: {(r["case"], r["init"]): r for r in records}
        for field, records in (("training", full["training"]), ("times", times), ("runs", full["runs"]))
    }


def verify_local(path, model, trained, timing, visits):
    """Match the three local records to an archive and check the checkpoint's type and weights."""
    for record, suffix, key in (
        (trained, ".json", model),
        (timing, ".times.json", model),
        (visits, ".adaptive.json", model + "/adaptive"),
    ):
        if json.loads(path.with_suffix(suffix).read_text()) != {**record, "case": key}:
            raise ValueError(f"Different local record for {path.name} {suffix}")
    scale.load(path, model, "adaptive")


def check_records(raw, settings, keys, cases, *, parameters=None):
    """Validate scale-compatible GPU runs before checking each study's data matches."""
    expected = json.loads(json.dumps(settings))
    fields = ("training", "times", "runs")
    if (
        any(raw.get(k) != v for k, v in expected.items())
        or not isinstance(raw.get("numpy"), str)
        or not raw["numpy"].strip()
        or any(tuple((r.get("case"), r.get("init")) for r in raw.get(f, [])) != keys for f in fields)
    ):
        raise ValueError("Unexpected study design or missing, reordered or mispaired records")
    files = set()
    normalized = {"training": [], "times": []}
    for (case, init), fit, timing, visits in zip(keys, raw["training"], raw["times"], raw["runs"], strict=True):
        _, model = cases[case]
        if any(type(r["init"]) is not int for r in (fit, timing, visits)) or any(
            type(fit.get(k)) is not int for k in ("updates", "parameters")
        ):
            raise ValueError("Invalid training counts")
        for field in ("sha256", "data"):
            if not isinstance(fit.get(field), str) or not re.fullmatch("[0-9a-f]{64}", fit[field]):
                raise ValueError("Invalid training digest")
        if fit["sha256"] in files or visits.get("sha256") != fit["sha256"]:
            raise ValueError("Repeated checkpoint or wrong weights used in assessment")
        files.add(fit["sha256"])
        for key, row in (("training", fit), ("times", timing)):
            normalized[key].append({**row, "case": model})
        expected_count = None if parameters is None else parameters[case]
        scale.verify_row(normalized["training"][-1], init, model, parameters=expected_count)
    scale_choice.costs(normalized, normalized["times"])


def validate(raw, folder=None, controls=scale.OUTPUT):
    check_records(raw, study.settings(), study.KEYS, study.CASES)
    refs = scale_references()
    samples = {}
    for (case, init), fit, timing, visits in zip(study.KEYS, raw["training"], raw["times"], raw["runs"], strict=True):
        condition, model = study.CASES[case]
        if condition == "unchanged":
            for field, record in (("training", fit), ("times", timing), ("runs", visits)):
                key = model + "/adaptive" if field == "runs" else model
                if refs[field][key, init] != {**record, "case": key}:
                    raise ValueError(f"Earlier scaling {field} changed for {case} {init}")
        if samples.setdefault((condition, init), fit["data"]) != fit["data"]:
            raise ValueError("The three predictors must see identical training data")
        if folder is not None:
            directory, _ = study.location(case, folder, controls)
            verify_local(motion.checkpoint(directory, model, init), model, fit, timing, visits)
    if len(set(samples.values())) != len(samples):
        raise ValueError("Training data repeated across conditions or seeds")
    if folder is not None:
        for init, condition in product(selection.INITS, physics.CASES):
            # Also fingerprints the three weight files against the sidecars checked above.
            study.check_data(init, condition, folder, controls)


def passed(d):
    return min(d["ordinary"], d["delayed"], d["minimum"]) > 0 and min(d["first"], d["second"]) >= 4


def priority(case, contrasts, matches=MATCHES):
    """Return the rank of one eligible intervention, or None if any reference vetoes it."""
    if case not in matches or set(contrasts) != {*trust.REFERENCE, matches[case]}:
        raise ValueError("Expected both CPU references and the unchanged GPU model of this type")
    scores = contrasts.values()
    if not all(passed(d) for d in scores):
        return None
    losses = sum(len(d["losses"]) for d in scores)
    failures = sum(sum(x > 0 for x in d["failures"]) for d in scores)
    floor = min(min(d["ordinary"], d["delayed"]) for d in scores)
    return losses, failures, -floor, case


def choose(rows, matches=MATCHES):
    eligible = [rank for k, contrasts in rows.items() if (rank := priority(k, contrasts, matches)) is not None]
    return min(eligible)[-1] if eligible else None


def comparisons(runs, cases, matches):
    # This checks all native and changed-goal identities, scores and planning budgets.
    gpu = choice.measurements(runs, cases, latency_selection.seeds)
    cpu = choice.summarize(json.loads(screen.SOURCE.read_text()))[0]
    values = {**{k: cpu[k] for k in trust.REFERENCE}, **gpu}
    rows = {
        case: {ref: choice.compare(values, case, ref) for ref in (*trust.REFERENCE, matched)}
        for case, matched in matches.items()
    }
    return values, rows, choose(rows, matches)


def summarize(raw, folder=None, controls=scale.OUTPUT):
    validate(raw, folder, controls)
    return comparisons(raw["runs"], study.CASES, MATCHES)


def _effects(values):
    lines = [
        "## Which changes helped across predictors?",
        "",
        "Each row subtracts the matching GPU control, then averages over the",
        "three predictors. Fits count positive changes among the six seeds",
        "after averaging predictors within each seed. Both higher counts",
        "predictors with higher means at both timings out of three.",
        "These summaries reuse the same starts. They describe the effects",
        "of the intervention and have no vote in selection.",
        "",
        "| Change | Ordinary | 40 ms | Fits | Both higher |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    contrasts = [
        *((LABELS[c], c, "unchanged") for c in LABELS if c != "unchanged"),
        ("Add direction to response", "combined", "response"),
        ("Add response to direction", "combined", "direction"),
        ("Add tick feedback to both", "all", "combined"),
    ]
    bodies = screen.trials.BODIES
    by_body = [
        table("Change", *(transfer_results.NAMES[b] for b in bodies)),
        table("---", *(["---:"] * len(bodies))),
    ]
    for label, left, right in contrasts:
        pairs = [(values[f"{left}-{m}"], values[f"{right}-{m}"]) for m in scale.MODES]
        gains = np.array([[a[key] - b[key] for key in ("main", "delayed")] for a, b in pairs])
        lines.append(
            table(
                label,
                *(f"{v:+.5f}" for v in gains.mean(axis=(0, 2))),
                counts((gains.mean(axis=0) > 0).sum(axis=1)),
                f"{(gains.mean(axis=2) > 0).all(axis=1).sum()}/3",
            )
        )
        by_body.append(
            table(
                label,
                *[
                    f"{np.mean([a[p + b] - ref[p + b] for a, ref in pairs for p in ('', 'delayed_')]):+.5f}"
                    for b in bodies
                ],
            )
        )
    lines.extend(detail("Change by body, averaged across both timings and all three predictors", by_body))
    lines += [
        "",
        "Direction changes force geometry and adds hidden rotation together.",
        "Response changes drag and drive strength together. The final row",
        "isolates reward timing after both changes to dynamics. We lack the",
        "two cases pairing reward timing with just one dynamics change.",
    ]
    return lines


def selection_tables(rows, matches=MATCHES, labels=NAMES, control="on unchanged data"):
    qualified = sorted(r for k, refs in rows.items() if (r := priority(k, refs, matches)) is not None)
    better = [refs for refs in rows.values() if all(min(d["ordinary"], d["delayed"]) > 0 for d in refs.values())]
    wins = sum(all(min(d["first"], d["second"]) >= 4 for d in refs.values()) for refs in better)
    lines = [
        "## Which settings qualified?",
        "",
        f"Of {len(rows)} interventions, **{len(better)}** raised both means against all three controls.",
        f"Of those, **{wins}** also won at least four of six pairs at each timing.",
        f"**{len(qualified)}** also kept a positive combined gain after omitting any one body.",
        "All three requirements apply separately to each reference.",
        "",
        "The minimum is the lowest mean gain across both timings and the six",
        "remaining bodies. Losses flag ordinary bodies and goal checks where",
        "the mean fell and at least five fits lost. Count those losses across",
        "the three comparisons, then count increases in ordinary failure types.",
        "Prefer lower counts in that order, then the largest worst timing gain",
        "across the three comparisons, then the case key. Use unrounded values.",
    ]
    if qualified:
        lines += [
            "",
            "| Qualified setting in order | Losses | Increased failure types | Worst timing gain |",
            "| --- | ---: | ---: | ---: |",
            *(table(labels[k], losses, fails, f"{-neg:+.5f}") for losses, fails, neg, k in qualified),
        ]
    names = {**transfer_results.NAMES, "moving": "Moving", "moving_benefit": "Moving benefit"}
    for ref in (None, *trust.REFERENCE):
        grid = [
            "| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |",
            "| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |",
        ]
        for k, refs in rows.items():
            d = refs[ref or matches[k]]
            losses = ", ".join(names[g] for g in d["losses"]) or "None"
            grid.append(table(labels[k], *changes(d), f"{d['minimum']:+.5f}", names[d["omit"]], losses))
        if ref is None:
            lines += ["", f"### Changes from the same GPU model {control}", "", *grid]
        else:
            lines.extend(detail("Changes from CPU " + labels[ref], grid))
    return lines


def score_tables(values, times, labels=NAMES):
    lines = [
        "## How did the individual models perform?",
        "",
        "Each row covers 24 starts per body and timing. A visit can have",
        "several failures. GPU seconds give the median over six fits for",
        "8,192 updates and copying results to the CPU, excluding setup,",
        "data generation and evaluation. The GPU controls reuse the",
        "earlier GPU fits and their recorded times.",
        "",
        "| Model | Ordinary | 40 ms | Failures | Delayed failures | GPU seconds |",
        "| --- | ---: | ---: | --- | --- | ---: |",
    ]
    fits = [table("Ordinary / 40 ms", *selection.INITS), table("---", *(["---:"] * len(selection.INITS)))]
    goals = [
        "Benefit subtracts the score under center feedback on that same task.",
        "",
        "| Model | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in values.items():
        seconds = [t["train_s"] for t in times if t["case"] == k]
        lines.append(
            table(
                labels[k],
                f"{v['main'].mean():+.5f}",
                f"{v['delayed'].mean():+.5f}",
                counts(v["trials_failures"]),
                counts(v["delayed_failures"]),
                f"{np.median(seconds):.3f}" if seconds else "—",
            )
        )
        fits.append(table(labels[k], *(f"{a:+.5f} / {b:+.5f}" for a, b in zip(v["main"], v["delayed"], strict=True))))
        measures = ("center", "ring", "feedback", "reversal", "moving", "moving_benefit")
        goals.append(table(labels[k], *(f"{v[key].mean():+.5f}" for key in measures)))
    lines.extend(detail("All six fits", fits))
    lines.extend(detail("Goal and feedback checks in the last ten seconds", goals))
    for prefix, label in (("", "Ordinary"), ("delayed_", "40 ms")):
        bodies = screen.trials.BODIES
        grid = [
            table("Model", *(transfer_results.NAMES[b] for b in bodies)),
            table("---", *(["---:"] * len(bodies))),
            *(table(labels[k], *(f"{v[prefix + b].mean():+.5f}" for b in bodies)) for k, v in values.items()),
        ]
        lines.extend(detail(f"{label} reward by body", grid))
    return lines


def report(raw, folder=None, controls=scale.OUTPUT):
    values, rows, candidate = summarize(raw, folder, controls)
    lines = [
        "# Do broader simulated motor dynamics transfer?",
        "",
        f"**Nominate {NAMES[candidate]} for independent testing.**"
        if candidate
        else "**Keep the existing recommendation.** No intervention passed all three comparisons.",
        "The [rule](physics-protocol.md) was fixed at `36a93e9` before training.",
        "This is a development screen on six reused training seeds (340–345)",
        "and 24 reused starts (44000–44023). It cannot establish performance",
        "on unseen tasks or choose an individual file for the live viewer.",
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
        "The original predictor has 4,058 weights. Attention and signed mixing",
        "have 4,073 each. All GPU models use Adaptive 8/16 and plan two 80 ms",
        "commands ahead. Compare each change with the same model trained on",
        "unchanged data and with both [CPU references](memory.md). The 18 GPU",
        "controls match the [earlier records](scale.md) including training data",
        "hashes, weights, visits and timing. The 90 new fits each use 32,768",
        "generated visits and 8,192 updates with batches of 256 command pairs.",
        "",
        "The same random half of visits within each family, layout and delay",
        "receives each change. The commands and goal sampling rule stay fixed.",
        "Reaching a different state can change a sampled goal. [Tick feedback](tick-feedback.md)",
        "uses the mean reward over four physics ticks with unchanged sensor inputs.",
        "",
        "Higher reward is better. Each mean weights the seven bodies equally.",
        "Each fit has four starts per body per timing. A visit lasts 20 seconds,",
        "with 250 decisions and 5,000 proposals. Fits count wins out of six",
        "with ordinary motors and with 40 ms delay, in order. Failure triples",
        "give planar crashes, cart falls and quad crashes. Positive changes",
        "in failures are worse.",
        "",
        *_effects(values),
        "",
        *selection_tables(rows),
        "",
        *score_tables(values, raw["times"]),
        "",
        "[Saved visits, training and times](./data/physics.json) ·",
        "[Generated worlds](../../lab/continual/attention/physics.py) ·",
        "[Validation and selection](../../lab/continual/attention/physics_choice.py)",
        "",
        "Regenerate with `.venv/bin/python -m lab.continual.attention.physics_choice`.",
        "Add `--check` to compare against this report. For local weights and",
        "regenerated training data also add `--verify lab/.cache/r7/physics`",
        "and `--controls lab/.cache/r7/scale`. These checks use no training",
        "or controller rollouts.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path, help="Verify local weights, records and regenerated data")
    parser.add_argument("--controls", type=Path, default=scale.OUTPUT, help="Earlier scaling checkpoints")
    args = parser.parse_args()
    saved = json.loads(study.SOURCE.read_text())
    content = report(saved, args.verify, args.controls)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the physics report")
    else:
        OUTPUT.write_text(content)
    print(content.splitlines()[2])
