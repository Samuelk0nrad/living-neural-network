"""Compare the same motor interventions before and after each stage of the physics budget experiment."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import archive, cohort
from . import pretrain_scale as study
from . import screen_archive as screens

BATCH = 48
HISTORY = 16
FIRST = 2377001
ROOT = cohort.FOLDER / "local-study" / "pretraining"
FIELDS = ("skill", "direction", "gain")
PANELS = ("pooled", *screens.FAMILIES)
STEPS = {"physics": study.PHYSICS, "goals": (8192, 6144), "online": (3072, 3072)}


def load_pair(fit, stage):
    """Match stage-local step labels, including the combined short goal checkpoint."""
    from . import pulse, train

    models, sources = [], {}
    spec = study.schedule(fit, "online" if stage == "online" else "goals")
    with np.load(study.trial(fit), allow_pickle=False) as archive:
        if list(archive["stages"]) != list(study.STAGES) or list(archive["cases"]) != list(study.CASES):
            raise ValueError("Unexpected archived stage order")
        hashes = archive["sources"][:, study.STAGES.index(stage)].tolist()
    steps = STEPS[stage]
    for case, step, digest in zip(study.CASES, steps, hashes, strict=True):
        validated = study.model(case, fit, stage)
        model, source = train._initialize(spec, study.path(case, fit, stage), "cpu")
        if source != {"seed": fit, "sha256": digest, "step": step}:
            raise ValueError("Unexpected checkpoint identity")
        if validated.query != "single" or validated.time_feature or model.time_feature:
            raise ValueError("Pulse diagnostic expects one private query and no extra time feature")
        if not all(
            np.array_equal(a, b.detach().numpy()) for a, b in zip(validated.arrays, model.parameters(), strict=True)
        ):
            raise ValueError("Torch and archive weights differ")
        sources[case] = dict(**source, query=validated.query, time_feature=validated.time_feature)
        models.append(model)
    return pulse.Packed(models).eval(), sources


def panel(report, name):
    return report["by_lesson"] if name == "pooled" else report["by_family"][name]


def measure(fit):
    from . import local_study, pulse, pulse_eval

    lessons = tuple(pulse.Lesson(case) for case in study.CASES)
    stages = {}
    seed = FIRST + 2 * study.FITS.index(fit)
    for stage in study.STAGES:
        net, sources = load_pair(fit, stage)
        data = pulse_eval.evaluate(
            net,
            lessons,
            shapes=local_study.VALIDATION,
            batch=BATCH,
            history=HISTORY,
            seed=seed,
            horizon=1,
            pattern="white",
            tape_steps=HISTORY + 8,
        )
        stages[stage] = {"sources": sources, "public40": data}
    return {"fit": fit, "stages": stages}


def summarize(rows, stage, group):
    metrics = {}
    scores = [panel(row["stages"][stage]["public40"], group) for row in rows]
    for test in screens.TESTS:
        for field in (*FIELDS, "permuted_skill"):

            def value(row, test=test, field=field):
                return row["permuted"][test]["skill"] if field == "permuted_skill" else row[test][field]

            a, b = np.array([[value(row[label]) for row in scores] for label in study.CASES])
            if not np.isfinite([a, b]).all():
                raise ValueError("Invalid metric")
            metrics[test + "_" + field] = {
                "short": a.mean(),
                "long": b.mean(),
                "delta": (b - a).mean(),
                "positive": int((b > a).sum()),
                "paired": (b - a).tolist(),
            }
    return metrics


def check(row, fit):
    """Match the actual checkpoint bytes, training schedules and observed outcomes."""
    if fit not in study.FITS or row["fit"] != fit or set(row["stages"]) != set(study.STAGES):
        raise ValueError("Unexpected comparison fits or stages")
    protocol = dict(
        screens.PULSE,
        device="cpu",
        dtype="torch.float32",
        batch=BATCH,
        history=HISTORY,
        horizon=1,
        tape_steps=HISTORY + 8,
        seed=FIRST + 2 * study.FITS.index(fit),
        shapes=screens.SHAPES,
        permuted="roll whole final hidden states by one life within each lesson",
        readout=dict.fromkeys(study.CASES, "single"),
    )
    targets = {}
    for stage, record in row["stages"].items():
        if record["public40"]["protocol"] != protocol:
            raise ValueError("Mismatched paired pulse settings")
        expected = {
            case: {
                "seed": fit,
                "step": step,
                "sha256": archive.digest(study.path(case, fit, stage)),
                "query": "single",
                "time_feature": False,
            }
            for case, step in zip(study.CASES, STEPS[stage], strict=True)
        }
        if record["sources"] != expected:
            raise ValueError("Unexpected checkpoint identity")
        screens._pulse(record["public40"], study.CASES, BATCH, targets)


def path(fit, root=ROOT):
    return root / f"fit-{fit}.json.gz"


def read(fit, root=ROOT):
    record = json.loads(gzip.decompress(path(fit, root).read_bytes()))
    check(record, fit)
    return record


def write(record, fit, root=ROOT):
    check(record, fit)
    file = path(fit, root)
    file.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with file.open("xb") as f:
        f.write(gzip.compress(data.encode(), mtime=0))


def summary(root=ROOT):
    rows = [read(i, root) for i in study.FITS]
    return {stage: {group: summarize(rows, stage, group) for group in PANELS} for stage in study.STAGES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        for i in study.FITS:
            r = measure(i)
            if args.replay:
                if r != read(i, args.out):
                    raise ValueError(f"Different replay at {i}")
            else:
                write(r, i, args.out)
            print("Replayed" if args.replay else "Measured", "pretraining probe", i, flush=True)


def validate():
    inventory = {path(i) for i in study.FITS}
    if set(ROOT.rglob("*.gz")) != inventory:
        raise ValueError("Incomplete intervention records")
    for i in study.FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def results(data):
    labels = {"physics": "Physics", "goals": "Goals", "online": "Online"}
    names = {
        "pooled": "Pooled",
        "base": "Simple",
        "arm": "Arm",
        "mechanism": "Mechanism",
        "flight": "Planar flight",
        "thrust": "3D thrust",
    }
    lines = [
        "# Can the controller still predict what a motor does?",
        "",
        "[Physics budget](pretrain-scale.md) · [Test design](physics-sprint-design.md) · [Round 12](README.md)",
        "",
        (
            "Longer physics practice improved the pooled single-motor prediction in all eight training pairs. "
            "After goal training, all sixteen pooled forecasts scored below the zero-effect baseline. "
            "Online practice recovered part of the accuracy. The two budgets looked much closer by this stage."
        ),
        "",
        (
            "A pulse changes one anonymous motor from −0.7 to +0.7 for 40 ms with all other commands zero. "
            "The model and simulator each compare two branches of the same state after 16 random commands. "
            "There is no physical time between the two private queries. "
            "The history is imposed even on a controller that would have chosen different commands."
        ),
        "",
        "## Single-motor prediction at each checkpoint",
        "",
        (
            "Short and long mean 2,048 and 8,192 physics updates. Each cell gives the mean over the same eight training fits. "
            "The count compares long to short within fit. Zero skill matches always predicting no effect. "
            "Skill is one minus squared prediction error divided by squared physical effect. "
            "Gain is predicted RMS divided by actual RMS. A gain of one has the right scale. "
            "The direction fraction weights each sign by the size of the actual effect and gives ties half credit."
        ),
        "",
        "| Stage | Family | Short skill | Long skill | Better fits | Short gain | Long gain | Short direction | Long direction |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stage in study.STAGES:
        for family in PANELS:
            row = data[stage][family]
            skill, direction, gain = (row["single_" + key] for key in FIELDS)
            lines.append(
                f"| {labels[stage]} | {names[family]} | {skill['short']:.3f} | {skill['long']:.3f} | "
                f"{skill['positive']}/8 | {gain['short']:.3f} | {gain['long']:.3f} | "
                f"{direction['short']:.3f} | {direction['long']:.3f} |"
            )
    lines += [
        "",
        "## What the pooled score hides",
        "",
        (
            "The pooled score sums errors across sensor values within a fit. Large responses dominate it. "
            "The 3D rotor simulation showed overprediction even immediately after physics practice. "
            "For the longer schedule after online practice, the pooled gain is below one and the 3D gain is above two. "
            "One global multiplier could make either side worse."
        ),
        "",
        (
            "As a control, exchange the complete recurrent state between lives before asking the question. "
            "Compare this with ordinary single pulses, reversing a whole vector of commands, and predicting the next reading change."
        ),
        "",
        "| Stage | Budget | Single | Exchanged memory | Whole vector | Next change |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for stage in study.STAGES:
        r = data[stage]["pooled"]
        for case in study.CASES:
            lines.append(
                f"| {labels[stage]} | {case.title()} | {r['single_skill'][case]:.4f} | "
                f"{r['single_permuted_skill'][case]:.4f} | {r['multi_skill'][case]:.4f} | {r['change_skill'][case]:.4f} |"
            )
    lines += [
        "",
        (
            "These measurements use the existing forecast output. They cannot distinguish a stale output from "
            "loss of information in the recurrent state. They also cannot establish why reward declined. "
            "The 3D test has 14 channels, four motors and two extra oscillators. It is separate from the public 38-channel quad."
        ),
        "",
        "## Reproduction",
        "",
        (
            "This exploratory check followed the registered [control comparison](pretrain-scale-design.md). "
            "Each fit uses a fresh block of 48 lives per family, reused across both budgets and all three stages. "
            "Seeds start at 2,377,001 and increase by two per fit. Within each fit the commands, sensor noise and environments "
            "are paired. The [eight records](local-study/pretraining/) include checkpoint digests, the protocol, family counts and measurements."
        ),
        "",
        "Run the command below in the training environment to regenerate the scores and compare every field.",
        "",
        "```sh",
        "python -m lab.continual.loop.pretrain_probe --replay",
        "```",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
