"""Audit the six-seed GPU scaling study and regenerate its locked development choice."""

import argparse
import hashlib
import json
import re
from itertools import product
from pathlib import Path

import numpy as np

from .. import latency_selection, refinement_choice, selection, transfer_results
from ..data import SHAPES
from . import choice, motion, motion_choice, scale, scale_data, screen, streams, trust

OUTPUT = trust.FOLDER / "scale.md"
NAMES = {
    **{k: choice.NAMES[k] for k in trust.REFERENCE},
    **{
        k: f"{case.replace('-', ' ').capitalize()}, {choice.NAMES[rule]}"
        for k, (case, rule) in scale.COMBINATIONS.items()
    },
}
FIT_KEYS = tuple(product(scale.CASES, selection.INITS))
RUN_KEYS = tuple(product(scale.COMBINATIONS, selection.INITS))


def data_hashes(init):
    """Independently check the original sample, then hash the nested data one layout at a time."""
    short, full = hashlib.sha256(), hashlib.sha256()
    for layout in range(len(SHAPES)):
        old = streams.pack(streams.labelled(init, layout, 1024, 32), 8)
        new = scale_data.dataset(init, layout, 8)
        for a, b in zip(old, new, strict=True):
            if len(a) != 8192 or len(b) != 65536 or a.tobytes() != b[: len(a)].tobytes():
                raise ValueError("The original CPU data are not an exact prefix")
            short.update(a)
            full.update(b)
    return {1: short.hexdigest(), 8: full.hexdigest()}


def validate(raw, folder=None):
    """Require one training file per configuration and seed, shared by both feedback rules."""
    expected = json.loads(json.dumps(scale.settings()))
    if (
        any(raw.get(k) != v for k, v in expected.items())
        or not isinstance(raw.get("numpy"), str)
        or not raw["numpy"].strip()
        or tuple((r["case"], r["init"]) for r in raw["training"]) != FIT_KEYS
        or tuple((r["case"], r["init"]) for r in raw["runs"]) != RUN_KEYS
    ):
        raise ValueError("Unexpected scaling protocol or missing pair")
    files, samples = {}, {}
    for (case, init), row in zip(FIT_KEYS, raw["training"], strict=True):
        path = None if folder is None else motion.checkpoint(folder, case, init)
        scale.verify_row(row, init, case, path)
        for field in ("data", "sha256"):
            if not isinstance(row[field], str) or not re.fullmatch("[0-9a-f]{64}", row[field]):
                raise ValueError("Invalid training digest")
        files[case, init] = row["sha256"]
        count = scale.REGIMES[scale.CASES[case][0]][0]
        if samples.setdefault((init, count), row["data"]) != row["data"]:
            raise ValueError("Different training samples within a matched group")
        if path is not None:
            scale.load(path, case, "fixed8")  # Check stored mode, shapes, dtypes and finite weights.
    if len(set(files.values())) != len(files) or len(set(samples.values())) != 2 * len(selection.INITS):
        raise ValueError("Repeated checkpoint or training data across seeds or budgets")
    for row in raw["runs"]:
        case, _ = scale.COMBINATIONS[row["case"]]
        if row["sha256"] != files[case, row["init"]]:
            raise ValueError("Assessment does not use the corresponding weights")
    if folder is not None:
        for i in selection.INITS:
            if data_hashes(i) != {count: samples[i, count] for count in (1, 8)}:
                raise ValueError("Cannot reproduce the training data")


def summarize(raw, folder=None):
    validate(raw, folder)
    # This also checks the exact body, goal, seed and planning budgets.
    values = choice.measurements(raw["runs"], scale.COMBINATIONS, latency_selection.seeds)
    cpu = choice.summarize(json.loads(screen.SOURCE.read_text()))[0]
    values.update({ref: cpu[ref] for ref in trust.REFERENCE})
    rows = {
        k: {ref: choice.compare(values, k, ref) for ref in trust.REFERENCE}
        for k in scale.COMBINATIONS
        if k not in scale.ANCHORS
    }
    return values, rows, choice.choose(rows)


def costs(raw, times, *, cases=scale.CASES):
    """Timing is descriptive and cannot affect any quality comparison."""
    devices = set()
    grouped = {case: [] for case in cases}
    for r, t in zip(raw["training"], times, strict=True):
        if (
            any(r[k] != t[k] for k in ("case", "init", "sha256"))
            or any(type(t[k]) not in (int, float) or not 0 < t[k] < np.inf for k in ("setup_s", "train_s"))
            or type(t["peak_bytes"]) is not int
            or t["peak_bytes"] <= 0
            or any(not isinstance(t[k], str) or not t[k].strip() for k in ("device", "torch", "cuda"))
        ):
            raise ValueError("Invalid or unpaired GPU timing")
        devices.add((t["device"], t["torch"], t["cuda"]))
        grouped[t["case"]].append(t)
    if len(devices) != 1:
        raise ValueError("Training hardware or software changed")
    return grouped


def controls():
    """Match the feedback rule, then change only the indicated training factors."""
    for left, right in (
        ("fresh", "replay"),
        ("small", "fresh"),
        ("medium", "small"),
        ("large", "small"),
        ("largest", "small"),
        ("large", "medium"),
        ("largest", "large"),
    ):
        yield (
            f"{left.capitalize()} vs {right}",
            [
                (f"{left}-{mode}/{rule}", f"{right}-{mode}/{rule}")
                for mode, rule in product(scale.MODES, trust.REFERENCE)
            ],
        )
    for left, right in (("attention", "original"), ("signed", "original"), ("attention", "signed")):
        yield (
            f"{left.capitalize()} vs {right}",
            [(f"{g}-{left}/{rule}", f"{g}-{right}/{rule}") for g, rule in product(scale.REGIMES, trust.REFERENCE)],
        )
    yield "Adaptive vs fixed", [(f"{case}/adaptive", f"{case}/fixed8") for case in scale.CASES]


def table(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def counts(numbers):
    return " / ".join(map(str, numbers))


def changes(d):
    return [
        f"{d['ordinary']:+.5f}",
        f"{d['delayed']:+.5f}",
        f"{d['first']} / {d['second']}",
        refinement_choice.failures(d["failures"]),
        refinement_choice.failures(d["delayed_failures"]),
    ]


def detail(title, lines):
    return ["", "<details>", f"<summary>{title}</summary>", "", *lines, "", "</details>"]


def contrasts(values):
    lines = [
        "## Did fresh data, more weights or a different way of reading history help?",
        "",
        "Each row averages the first setting minus its matched controls.",
        "The second column counts comparisons where both mean rewards rose.",
        "The third counts how many of those gains also increased at least",
        "one type of ordinary failure. Each count uses the same denominator.",
        "The same seeds, starts and weights recur in these comparisons.",
        "The counts describe a pattern across settings, with only six training seeds.",
        "",
        "| Comparison | Both higher | Both higher with more failures | Ordinary | 40 ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    detail_rows = [
        "| Model | Matched control | Ordinary | 40 ms | Fits | Failures | Delayed failures |",
        "| --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for title, pairs in controls():
        results = [choice.compare(values, k, ref) for k, ref in pairs]
        better = [d for d in results if min(d["ordinary"], d["delayed"]) > 0]
        costlier = sum(max(d["failures"]) > 0 for d in better)
        lines.append(
            table(
                title,
                f"{len(better)}/{len(results)}",
                f"{costlier}/{len(results)}",
                *[f"{np.mean([d[key] for d in results]):+.5f}" for key in ("ordinary", "delayed")],
            )
        )
        detail_rows.extend(table(NAMES[k], NAMES[ref], *changes(d)) for (k, ref), d in zip(pairs, results, strict=True))
    lines += [
        "",
        "Replay trains on 4,096 generated visits eight times. Fresh uses 32,768",
        "visits once at the same batch size, processing the same number of",
        "examples in a different order. Small uses the same worlds as Fresh",
        "with eight times the batch size and eight passes.",
        "That comparison changes batch size and examples processed together.",
        "Small through Largest hold the examples, order and schedule fixed.",
        "",
        "Attention retrieves sensor movements using a normalized weighted average.",
        "Signed starts from the same weights and allows negative contributions.",
        "Original uses the shared predictor without retrieval. Its width changes",
        "to match the parameter count within 1%. All three see eight past commands.",
        "A gain for a specific change requires higher reward at both timings against",
        "its own control. The last row changes only the feedback rule at inference.",
    ]
    lines.extend(detail("Every matched comparison, including changes in failures", detail_rows))
    return lines


def numerical_controls(values):
    previous = motion_choice.summarize(json.loads(motion.SOURCE.read_text()))[0]
    lines = [
        "## Did the same schedule give the same controller?",
        "",
        "These differences subtract [earlier CPU fits](motion.md) from the",
        "corresponding GPU replays. The original, attention and signed comparisons",
        "with fixed feedback match the old motion study. The adaptive control uses",
        "the [archived feedback comparison](memory.md). A new numerical implementation",
        "and training precision (32-bit CUDA versus 64-bit CPU) can change",
        "decisions even at fixed size and data.",
        "",
        "| Replay minus CPU | Ordinary | 40 ms | Fits | Failures | Delayed failures |",
        "| --- | ---: | ---: | --- | --- | --- |",
    ]
    for mode, rule in (*[(m, "fixed8") for m in scale.MODES], ("original", "adaptive")):
        k = f"replay-{mode}/{rule}"
        ref = mode if rule == "fixed8" else rule
        d = choice.compare({k: values[k], ref: previous[ref]}, k, ref)
        lines.append(table(NAMES[k], *changes(d)))
    return lines


def outcomes(values):
    ordered = (*trust.REFERENCE, *scale.COMBINATIONS)
    lines = [
        "## What did the controllers achieve?",
        "",
        "The first two rows are the archived CPU controls. Higher reward is better.",
        "Failures count all incidents across 24 visits per mechanism, including",
        "restarts. The two feedback rules share the same frozen weights within each fit.",
        "",
        "| Model | Ordinary | 40 ms | Failures | Delayed failures |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    goals = [
        "Scores cover the last ten seconds. Benefit subtracts the score of",
        "a controller given center feedback while evaluated on the other goal.",
        "",
        "| Model | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pairs = [
        table("Ordinary / 40 ms", *selection.INITS),
        table("---", *(["---:"] * len(selection.INITS))),
    ]
    for k in ordered:
        v = values[k]
        lines.append(
            table(
                NAMES[k],
                f"{v['main'].mean():+.5f}",
                f"{v['delayed'].mean():+.5f}",
                counts(v["trials_failures"]),
                counts(v["delayed_failures"]),
            )
        )
        goals.append(
            table(
                NAMES[k],
                *[
                    f"{v[m].mean():+.5f}"
                    for m in ("center", "ring", "feedback", "reversal", "moving", "moving_benefit")
                ],
            )
        )
        pairs.append(table(NAMES[k], *[f"{a:+.5f} / {b:+.5f}" for a, b in zip(v["main"], v["delayed"], strict=True)]))
    lines.extend(detail("All six training seeds by model", pairs))
    lines.extend(detail("Changed goals and feedback checks", goals))
    for prefix, label in (("", "Ordinary"), ("delayed_", "40 ms")):
        bodies = screen.trials.BODIES
        body_rows = [
            table("Model", *(transfer_results.NAMES[b] for b in bodies)),
            table("---", *(["---:"] * len(bodies))),
        ]
        for k in ordered:
            body_rows.append(table(NAMES[k], *(f"{values[k][prefix + b].mean():+.5f}" for b in bodies)))
        lines.extend(detail(f"{label} reward by body", body_rows))
    return lines


def decision(rows, candidate):
    passed = [k for k, both in rows.items() if choice.choose({k: both})]
    means = [both for both in rows.values() if all(min(d["ordinary"], d["delayed"]) > 0 for d in both.values())]
    wins = sum(all(min(d["first"], d["second"]) >= 4 for d in both.values()) for both in means)
    lines = [
        "## Which settings qualified?",
        "",
        "Against **each** CPU reference, require higher ordinary and delayed",
        "reward with at least four of six paired wins at each timing. Minimum",
        "is the lowest combined change after leaving out any one body. It must",
        "also be positive. Losses flag ordinary bodies and goal checks that fell",
        "in the mean and in at least five fits. Rank qualifiers by fewer losses,",
        "then fewer increases in ordinary failure types across both comparisons,",
        "then the highest worst timing gain, then the setting key.",
        "",
        f"Of {len(rows)} alternatives, {len(means)} raised both means against both references.",
        f"Of those, {wins} also met the paired win requirement.",
        f"**{len(passed)} passed all checks**, including dropping each body in turn.",
        "Both original GPU replays are calibration controls and cannot qualify.",
    ]
    if candidate:
        lines += ["", "Settings that passed all checks", "", *(f"- {NAMES[k]}" for k in passed)]
    names = {**transfer_results.NAMES, "moving": "Moving", "moving_benefit": "Moving benefit"}
    for ref in trust.REFERENCE:
        comparisons = [
            "| Model | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum | Omitted | Losses |",
            "| --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |",
        ]
        for k, both in rows.items():
            d = both[ref]
            comparisons.append(
                table(
                    NAMES[k],
                    *changes(d),
                    f"{d['minimum']:+.5f}",
                    names[d["omit"]],
                    ", ".join(names[n] for n in d["losses"]) or "None",
                )
            )
        lines.extend(detail(f"Selection against CPU {NAMES[ref]}", comparisons))
    return lines


def timing(raw, times):
    by_case = costs(raw, times)
    device = times[0]
    lines = [
        "## What did training cost?",
        "",
        f"Measured on {device['device']} with PyTorch {device['torch']} and CUDA {device['cuda']}.",
        "Setup includes transfer, warm-up, graph capture and optimizer preparation.",
        "Training covers 8,192 updates and copying results back to the CPU, timed",
        "with synchronization. Medians and ranges use six fits. Peak gives the",
        "largest recorded GPU tensor memory use in MiB across those fits.",
        "Data generation, checkpoint checks and CPU control are outside these",
        "timings. They do not measure decision latency or equalize compute.",
        "",
        "| Predictor | Weights | Visits | Batch | Pairs processed | Setup s | Training s | Range s | Peak MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case, records in by_case.items():
        blocks, _, batch, _ = scale.REGIMES[scale.CASES[case][0]]
        setup = np.median([r["setup_s"] for r in records])
        seconds = [r["train_s"] for r in records]
        peak = max(r["peak_bytes"] for r in records) / 2**20
        lines.append(
            table(
                case.replace("-", " ").capitalize(),
                f"{scale.dimensions(case)[2]:,}",
                f"{4096 * blocks:,}",
                batch,
                f"{motion.UPDATES * batch:,}",
                f"{setup:.3f}",
                f"{np.median(seconds):.2f}",
                f"{min(seconds):.2f}–{max(seconds):.2f}",
                f"{peak:.1f}",
            )
        )
    return lines


def report(raw, times, folder=None):
    values, rows, candidate = summarize(raw, folder)
    lines = [
        "# Can a larger predictor or more generated worlds improve control?",
        "",
        f"**Nominate {NAMES[candidate]} for fresh testing.**"
        if candidate
        else "**Keep the existing controllers.** No alternative passed both CPU comparisons.",
        "The [rule](scale-protocol.md) was locked at `7475e2d`. All 108 fits",
        "use development seeds 340–345. Every file runs with both feedback rules",
        "on starts 44000–44023. These reused examples cannot establish transfer",
        "to new bodies or justify changing the [live file](checkpoint-choice.md).",
        "",
        "Each primary mean weights seven bodies equally with four starts per fit per body.",
        "Each 20 s visit uses 250 decisions and 5,000 proposals. Ordered pairs",
        "of fit counts give ordinary and 40 ms wins out of six. Failure triples",
        "give planar drone crashes, cart falls and quad crashes in that order.",
        "Positive failure changes are worse. Selection uses unrounded values.",
        "",
        "Fixed 8 fits reward from the latest eight outcomes. Adaptive 8/16 uses",
        "two recent outcomes to weigh shorter and longer fits. Both plan two",
        "80 ms commands ahead. The trained network stays frozen during a visit.",
    ]
    if candidate:
        lines += [
            "",
            "| Nominee minus control | Ordinary | 40 ms | Fits | Failures | Delayed failures | Minimum |",
            "| --- | ---: | ---: | --- | --- | --- | ---: |",
        ]
        matched = [ref for _, pairs in controls() for k, ref in pairs if k == candidate]
        for ref in (*trust.REFERENCE, *matched):
            d = choice.compare(values, candidate, ref)
            lines.append(table(NAMES[ref], *changes(d), f"{d['minimum']:+.5f}"))
    for section in (
        contrasts(values),
        numerical_controls(values),
        outcomes(values),
        decision(rows, candidate),
        timing(raw, times),
    ):
        lines += ["", *section]
    lines += [
        "",
        "[Training and visits](./data/scale.json) · [Measured times](./data/scale-times.json) ·",
        "[Training code](../../lab/continual/attention/scale.py) ·",
        "[Validation and selection](../../lab/continual/attention/scale_choice.py)",
        "",
        "Regenerate with `.venv/bin/python -m lab.continual.attention.scale_choice`.",
        "Use `--check` to verify this report. Adding `--verify lab/.cache/r7/scale`",
        "checks every local weight file and regenerates the data hashes, including",
        "the exact original data prefix. Neither option trains or evaluates a policy.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify", type=Path, help="Check all weights in DIR and regenerate training data")
    args = parser.parse_args()
    saved = json.loads(scale.SOURCE.read_text())
    content = report(saved, json.loads(scale.TIMES.read_text()), args.verify)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the scaling report")
    else:
        OUTPUT.write_text(content)
    print(content.splitlines()[2])
