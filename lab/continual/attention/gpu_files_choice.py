"""Audit the shared-start screen and decide whether one exact GPU file earns a separate test."""

import argparse
import json
from itertools import product

import numpy as np

from .. import transfer_results
from . import checkpoints, gpu_files_shortlist, scale_choice, trust
from . import gpu_files as study
from .scale_choice import counts, table

OUTPUT = trust.FOLDER / "gpu-files.md"


def summarize(raw):
    files = study.controllers(*gpu_files_shortlist.checked())
    expected = json.loads(json.dumps(study.settings(files)))
    if any(raw.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected shared-start protocol or controller identities")
    groups = {(spec["init"], spec["case"]): [] for spec in files}
    for (seed, spec), run in zip(product(study.SEEDS, files), raw["runs"], strict=True):
        if run["seed"] != seed or any(run.get(k) != v for k, v in spec.items()):
            raise ValueError("Unpaired file, feedback rule or start")
        for timing in checkpoints.TIMINGS:
            trials = run[timing]
            transfer_results.validate_visits(trials, (seed,), bodies=checkpoints.BODIES)
            if any(t["decisions"] != 250 or t["proposals"] != 5000 or t["crashes"] > 20 for t in trials):
                raise ValueError("Unexpected proposal budget or failure count")
        groups[run["init"], run["case"]].append(run)
    rows = {}
    for key, visits in groups.items():
        scores = np.asarray([[[t["mean"] for t in r[k]] for k in checkpoints.TIMINGS] for r in visits])
        counts_by_start = np.asarray(
            [
                [[t["crashes"] for t in r[k] if t["body"] in checkpoints.FAILURES] for k in checkpoints.TIMINGS]
                for r in visits
            ]
        )
        rows[key] = {
            "sha256": visits[0]["sha256"],
            "parameters": visits[0]["parameters"],
            "mean": scores.mean(axis=(0, 2)),
            "bodies": scores.mean(axis=0),
            "failures": counts_by_start.sum(axis=0),
        }
    return rows


def rank(rows):
    def priority(k):
        criteria = gpu_files_shortlist.priority(rows[k], rows[study.REFERENCE], rows[study.DEFAULT], average_gain=False)
        return (*criteria, *k)

    return sorted((k for k in rows if k not in study.CONTROLS), key=priority)


def nominee(rows):
    first = rank(rows)[0]
    return first if np.all(rows[first]["mean"] > rows[study.REFERENCE]["mean"]) else None


def choose(raw):
    return nominee(summarize(raw))


def label(key):
    i, case = key
    return f"{scale_choice.NAMES[case]}, fit {i}"


def report(raw):
    rows = summarize(raw)
    ordered = rank(rows)
    best = ordered[0]
    chosen = nominee(rows)
    gain = rows[best]["mean"] - rows[study.REFERENCE]["mean"]
    lines = [
        "# Which GPU file held up on the same starts?",
        "",
        f"**Nominate {label(best)} for a separate test.**"
        if chosen
        else "**Stop here.** No GPU file raised both timing means over Adaptive 341.",
        f"The leading GPU file ({label(best)}) changed ordinary reward by {gain[0]:+.5f}",
        f"and reward with 40 ms motor delay by {gain[1]:+.5f} against Adaptive 341.",
        "The [rule](gpu-files-protocol.md) was locked at `ce54533` before these",
        "starts. Choosing the leader on these data can overstate its advantage.",
        "",
        "## Results for all eight controllers",
        "",
        "Each [shortlisted file](gpu-shortlist.md) and both controls saw starts",
        "94000–94015 on seven equally weighted bodies at each timing. Across",
        "1,792 visits of 20 seconds each, the controllers made 448,000 decisions",
        "and considered 8,960,000 proposals. Only the six GPU files compete.",
        "",
        "Rank by the smaller gain over Adaptive 341. Exact ties favor fewer types",
        "of increased ordinary failures against fixed 460, higher combined reward,",
        "fewer parameters, lower training seed and then case key. Calculations use",
        "full precision. Failures count planar crashes, cart falls and quad crashes",
        "over 16 starts each. Automatic restarts can produce multiple incidents.",
        "",
        "| Controller | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for key in (*study.CONTROLS, *ordered):
        row = rows[key]
        lower = min(row["mean"] - rows[study.REFERENCE]["mean"])
        lines.append(
            table(
                label(key), *(f"{x:+.5f}" for x in row["mean"]), f"{lower:+.5f}", *(counts(x) for x in row["failures"])
            )
        )
    lines += [
        "",
        "## Leading file and failure costs",
        "",
        f"Fit {best[0]}, case `{best[1]}` with {rows[best]['parameters']:,} weights.",
        "",
        f"SHA-256 `{rows[best]['sha256']}`",
    ]
    for ref in study.CONTROLS:
        diff = rows[best]["failures"] - rows[ref]["failures"]
        lines += [
            "",
            f"Relative to {label(ref)}, the file had {diff[0, 0]:+d} planar crashes,",
            f"{diff[0, 1]:+d} cart falls and {diff[0, 2]:+d} quad crashes with ordinary motors.",
            f"The delayed changes were {diff[1, 0]:+d}, {diff[1, 1]:+d} and {diff[1, 2]:+d}.",
        ]
    lines += [
        "",
        "| Body | Ordinary vs Adaptive 341 | 40 ms vs Adaptive 341 | Ordinary vs 460 | 40 ms vs 460 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for j, body in enumerate(checkpoints.BODIES):
        differences = [rows[best]["bodies"][:, j] - rows[ref]["bodies"][:, j] for ref in study.CONTROLS]
        lines.append(table(transfer_results.NAMES[body], *(f"{x:+.5f}" for x in np.concatenate(differences))))
    lines += [
        "",
        "The live default remains fixed 460. This screen does not decide which",
        "[training recipe](scale.md) generalizes best. No additional mechanism",
        "or hidden goal test entered either stage of the file ranking.",
        "",
        "[Saved visits](./data/gpu-files.json) · [Evaluation](../../lab/continual/attention/gpu_files.py) ·",
        "[Ranking](../../lab/continual/attention/gpu_files_choice.py)",
        "",
        "Check with `.venv/bin/python -m lab.continual.attention.gpu_files_choice --check`.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    saved = json.loads(study.SOURCE.read_text())
    content = report(saved)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the GPU file report")
    else:
        OUTPUT.write_text(content)
    print(content.splitlines()[2])
