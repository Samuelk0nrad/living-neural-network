"""Verify and report the 128-step motion-history experiment and its four paired controls."""

import argparse
import json
import re
from itertools import product
from pathlib import Path

import numpy as np

from .. import (
    file_trials,
    latency_selection,
    refinement_choice,
    selection,
    transfer_results,
)
from . import choice, horizon, motion, screen, streams, trust

OUTPUT = trust.FOLDER / "horizon-results.md"
NAMES = {
    "original": "Dense 8",
    **{k: choice.NAMES[k] for k in trust.REFERENCE},
    **{f"{mode}-{h}": f"{mode.title()} {h}" for mode, h in product(horizon.MODES, horizon.HISTORIES)},
}
MATCHES = {f"{m}-128": (f"{m}-8", f"{m}-32") for m in horizon.MODES}


def validate(raw, folder=None):
    settings = json.loads(json.dumps(horizon.settings()))
    if any(raw.get(k) != v for k, v in settings.items()) or [(r["init"], r["case"]) for r in raw["runs"]] != list(
        product(selection.INITS, horizon.CASES)
    ):
        raise ValueError("Unexpected history settings or missing pairs")
    sources, seen = {}, set()
    for r in raw["runs"]:
        case, init = r["case"], r["init"]
        layouts, digest = tuple(r["layout_sha256"]), r["sha256"]
        if (
            len(layouts) != len(horizon.SHAPES)
            or any(not re.fullmatch("[0-9a-f]{64}", s) for s in (*layouts, digest))
            or layouts != sources.setdefault(init, layouts)
            or digest in seen
        ):
            raise ValueError("Unmatched visits or duplicate checkpoint")
        seen.add(digest)
        net = horizon.model(init, case)
        if r["initial_sha256"] != horizon._digest(net.weights) or r["parameters"] != sum(w.size for w in net.weights):
            raise ValueError("Unexpected initial parameters")
        if r["updates"] != motion.UPDATES or any(not 0 < r[k] < np.inf for k in ("training_cpu_s", "assessment_cpu_s")):
            raise ValueError("Invalid training budget or CPU times")
        if folder is not None:
            path = motion.checkpoint(folder, case, init)
            if file_trials.fingerprint(path) != digest:
                raise ValueError("Checkpoint changed")
            horizon.load(path, case)
    if len(set(sources.values())) != len(selection.INITS):
        raise ValueError("Reused training visits across seeds")
    if folder is not None:
        # A common but incorrect source could still match within a pair.
        n = horizon.VISITS // len(horizon.SHAPES)
        for init, layouts in sources.items():
            for layout, checksum in enumerate(layouts):
                raw_visits = streams.labelled(init, layout, n, horizon.LENGTH)
                if horizon._digest(raw_visits) != checksum:
                    raise ValueError("Regenerated visits differ from the recorded training data")


def choose(controls, direct):
    """Only direct history winners enter the locked two-reference ranking."""
    finalists = {}
    for case, refs in MATCHES.items():
        if set(direct[case]) != set(refs):
            raise ValueError("Missing a matched history comparison")
        if all(
            min(d["ordinary"], d["delayed"], d["minimum"]) > 0 and min(d["first"], d["second"]) >= 4
            for d in direct[case].values()
        ):
            finalists[case] = controls[case]
    return choice.choose(finalists)


def summarize(raw, folder=None):
    validate(raw, folder)
    values = choice.measurements(raw["runs"], horizon.CASES, latency_selection.seeds)
    short = choice.summarize(json.loads(screen.SOURCE.read_text()))[0]
    values.update({k: short[k] for k in trust.REFERENCE})
    controls = {k: {ref: choice.compare(values, k, ref) for ref in trust.REFERENCE} for k in horizon.CASES}
    direct = {k: {ref: choice.compare(values, k, ref) for ref in refs} for k, refs in MATCHES.items()}
    return values, controls, direct, choose(controls, direct)


def contrasts(rows):
    lines = [
        "| Model minus control | Ordinary | 40 ms | Wins | Minimum | Failures | With delay | Consistent losses |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for case, ref, d in rows:
        losses = ", ".join(transfer_results.NAMES.get(x, x.replace("_", " ")) for x in d["losses"]) or "None"
        lines.append(
            f"| {NAMES[case]} − {NAMES[ref]} | {d['ordinary']:+.5f} | {d['delayed']:+.5f} | "
            f"{d['first']} / {d['second']} | {d['minimum']:+.5f} | {refinement_choice.failures(d['failures'])} | "
            f"{refinement_choice.failures(d['delayed_failures'])} | {losses} |"
        )
    return lines


def report(raw, folder=None):
    values, controls, direct, candidate = summarize(raw, folder)
    wins = [direct[k][refs[0]] for k, refs in MATCHES.items()]
    rover = [(values[k]["rover"] - values[refs[0]]["rover"]).mean() for k, refs in MATCHES.items()]
    lines = [
        "# Does a 128-step motion history improve control?",
        "",
        f"**Nominate {NAMES[candidate]} for independent testing.**"
        if candidate
        else "**Neither 128-step model qualified for independent testing.**",
        "Against its own eight-step control, attention won",
        f"{wins[0]['first']}/6 ordinary and {wins[0]['second']}/6 delayed pairs. Signed matching won",
        f"{wins[1]['first']}/6 ordinary and {wins[1]['second']}/6 delayed pairs. Each comparison needed",
        "at least four wins at each timing.",
        "",
        "The tradeoff was clearest on the cart and the rover. Compared with",
        "the eight-step models, ordinary cart falls changed by",
        f"{wins[0]['failures'][1]:+d} for attention and {wins[1]['failures'][1]:+d} for signed matching over 24 visits.",
        f"Mean ordinary rover reward changed by {rover[0]:+.3f} and {rover[1]:+.3f} respectively.",
        "",
        "The [protocol](horizon-protocol.md) was fixed at `83ee152` before training.",
        "The six development seeds and 24 starts have informed earlier decisions.",
        "These results cannot establish performance on new starts or a new body.",
        "",
        "## What changed when only the motion history grew?",
        "",
        "The seven new settings used the same 512 visits of 256 commands per fit.",
        "Half the training examples had at least 128 real transitions available.",
        "The longest model could read the last 10.24 seconds of movement.",
        "All six retrieval models started from identical parameters within",
        "each seed. Each predicted two future outcomes and used the latest",
        "eight measured rewards. Longer motion histories changed neither window.",
        "",
        "Positive reward changes favor the first model. Wins count improved",
        "fits out of six at ordinary and delayed timing. Minimum shows the",
        "worst combined mean change when leaving one body out. Failures count",
        "planar crashes, cart falls and quad crashes, in order. A positive",
        "failure change is worse. A consistent loss requires a lower mean",
        "and at least five losing fits on a body or goal check.",
        "",
        *contrasts((k, ref, d) for k, refs in direct.items() for ref, d in refs.items()),
        "",
        "The [earlier command audit](motion-command.md) found that longer history",
        "could improve short-term choices on generated states while hurting",
        "sustained control. This study measures sustained control. We trained",
        "each history length separately, so a change can come from the weights",
        "learned during training, the older evidence available during control,",
        "or both. Masking that evidence in a frozen model would separate these",
        "effects more directly.",
        "",
        "## What changed on individual bodies?",
        "",
        "Each cell gives ordinary / 40 ms reward changes. The longer window",
        "reads 128 transitions. Subtract the indicated shorter window using the",
        "same matching rule and training visits. These per-body differences",
        "describe the tradeoffs. The controller always uses one global rule.",
        "",
        "| Body | Attention vs 8 | Attention vs 32 | Signed vs 8 | Signed vs 32 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for body in screen.trials.BODIES:
        cells = [transfer_results.NAMES[body]]
        for case, refs in MATCHES.items():
            for ref in refs:
                delta = [(values[case][field] - values[ref][field]).mean() for field in (body, "delayed_" + body)]
                cells.append(" / ".join(f"{x:+.4f}" for x in delta))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Did the models beat the existing controllers?",
        "",
        "The first two rows use 4,096 shorter visits of 32 commands in",
        "training. Dense 8 keeps the original architecture on the new long",
        "visits. This changes how many worlds the model sees and which goals",
        "the training path reaches. Each primary mean gives equal weight",
        "to seven bodies with four starts per fit. Failures cover 24 visits",
        "per body with multiple restarts possible.",
        "",
        "| Model | Ordinary | 40 ms | Ring benefit | Reversal | Moving | Failures | With delay |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for case in (*trust.REFERENCE, *horizon.CASES):
        v = values[case]
        fields = [f"{v[k].mean():+.5f}" for k in ("main", "delayed", "feedback", "reversal", "moving")]
        fields.extend(" / ".join(map(str, v[k])) for k in ("trials_failures", "delayed_failures"))
        lines.append(f"| {NAMES[case]} | " + " | ".join(fields) + " |")
    for ref in trust.REFERENCE:
        lines += [
            "",
            f"### Paired changes from {NAMES[ref]}",
            "",
            *contrasts((k, ref, d[ref]) for k, d in controls.items()),
        ]
    lines += [
        "",
        "## How much CPU time did this take?",
        "",
        "Each fit used 229,376 simulated commands including forks, 32,768",
        "matched pairs and 8,192 parameter updates. Training includes generation,",
        "packing, saving and reloading the model. Assessment includes the full",
        "primary and goal visits. Times cover six single-threaded jobs per",
        "setting, with up to nine workers in parallel. CPU placement and",
        "other jobs affect the measurements. The arithmetic costs can differ",
        "even at equal parameter counts.",
        "",
        "| Model | Weights | Median fit CPU s | Fit range | Median assessment CPU s |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for case in horizon.CASES:
        runs = [r for r in raw["runs"] if r["case"] == case]
        train = [r["training_cpu_s"] for r in runs]
        assess = [r["assessment_cpu_s"] for r in runs]
        lines.append(
            f"| {NAMES[case]} | {runs[0]['parameters']:,} | {np.median(train):.1f} | "
            f"{min(train):.1f}–{max(train):.1f} | {np.median(assess):.1f} |"
        )
    lines += [
        "",
        "## Reproduce the comparison",
        "",
        "Check the [saved visits and timings](./data/horizon.json) against the",
        "[short-visit references](./data/memory.json) without retraining.",
        "",
        "```sh",
        ".venv/bin/python -m lab.continual.attention.horizon_results --check",
        "```",
        "",
        "To regenerate all 42 fits in a separate directory, run the commands below",
        "from the project root. Compare hashes and trial records separately from",
        "the machine-dependent timings.",
        "",
        "```sh",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        "dir=$(mktemp -d)",
        "nice -n 10 .venv/bin/python -m lab.continual.attention.horizon --jobs 9 \\",
        '  --folder "$dir" --output "$dir/horizon.json"',
        '.venv/bin/python -m lab.continual.attention.horizon_results --compare "$dir/horizon.json" --verify "$dir"',
        "```",
    ]
    return "\n".join(lines) + "\n"


def comparable(raw):
    return [{k: v for k, v in r.items() if k not in ("training_cpu_s", "assessment_cpu_s")} for r in raw["runs"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--compare", type=Path, help="Compare a rerun with the original records, ignoring CPU time")
    parser.add_argument("--verify", type=Path, help="Regenerate all visits and verify checkpoints in this directory")
    args = parser.parse_args()
    saved = json.loads(horizon.SOURCE.read_text())
    if args.compare:
        validate(saved)
        second = json.loads(args.compare.read_text())
        summarize(second, args.verify)
        if comparable(saved) != comparable(second):
            raise SystemExit("Training or assessment changed")
        print("All 42 fits and visits matched")
    else:
        content = report(saved, args.verify)
        if args.check:
            if OUTPUT.read_text() != content:
                raise SystemExit("Regenerate the history report")
        else:
            OUTPUT.write_text(content)
        print(summarize(saved)[-1])
