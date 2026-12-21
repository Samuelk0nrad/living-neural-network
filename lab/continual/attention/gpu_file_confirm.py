"""Confirm one selected GPU file. Run visits and single-CPU decision timing as separate phases."""

import argparse
import json
from datetime import UTC, datetime
from functools import cache
from itertools import product
from pathlib import Path

from .. import file_trials, motion_check, ring
from ..run import run
from . import gpu_files, gpu_files_choice, latency, model_latency, scale, trust

SOURCE = trust.FOLDER / "data/gpu-file-confirm.json"
TIMES = trust.FOLDER / "data/gpu-file-latency.json"
SEEDS = tuple(range(95000, 95096))
BODIES = motion_check.BODIES
MODELS = ("gpu", "adaptive", "candidate")  # Dashboard aliases for the nominee, Adaptive 341 and fixed 460.
RESAMPLING = 7313


def selected():
    """Require the published selection, including its chosen feedback rule and file digest."""
    raw = json.loads(gpu_files.SOURCE.read_text())
    key = gpu_files_choice.choose(raw)
    if key is None:
        raise ValueError("No GPU file qualified. Do not open the confirmation starts.")
    if gpu_files_choice.OUTPUT.read_text() != gpu_files_choice.report(raw):
        raise ValueError("The published choice does not match the screen")
    by_key = {(r["init"], r["case"]): r for r in raw["controllers"]}
    return {alias: by_key[k] for alias, k in zip(MODELS, (key, *gpu_files.CONTROLS), strict=True)}


def settings(files):
    return {
        **gpu_files.settings(files),
        "seeds": SEEDS,
        "bodies": BODIES,
        "families": ring.FAMILIES,
        "resampling": RESAMPLING,
    }


@cache
def _worker_files():
    """Validate the one permitted choice once in each process."""
    return selected()


def measure(seed, model, folder):
    if seed not in SEEDS or model not in MODELS:
        raise ValueError("Expected the nominated file or a fixed control and a designated start")
    spec = _worker_files()[model]
    net = gpu_files.load(spec, folder)
    outcomes = file_trials.measurements(seed, net, 4, "radius-square", BODIES)
    return {**spec, "model": model, "seed": seed, **outcomes}


def timing(folder):
    """Time the actual nominee, preserving raw phase durations for all four layouts."""
    spec = selected()["gpu"]
    system = model_latency.machine()
    net = gpu_files.load(spec, folder)
    start = datetime.now(UTC).isoformat()
    layouts = latency.measure(
        net, latency.SEED, samples=model_latency.SAMPLES, warmup=model_latency.WARMUP, prefill=model_latency.PREFILL
    )
    end = datetime.now(UTC).isoformat()
    for row in layouts.values():
        del row["us"]  # Recompute from integer samples in the report.
    return {
        **system,
        **model_latency.settings(),
        "controller": spec,
        "start": start,
        "end": end,
        "layouts": layouts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("visits", "timing"))
    parser.add_argument("--folder", type=Path, default=scale.OUTPUT, help="Directory holding the selected GPU file")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.phase == "timing":
        if args.jobs != 1:
            parser.error("Use a single pinned CPU for timing")
        data = timing(args.folder)
        target = args.output or TIMES
        target.parent.mkdir(parents=True, exist_ok=True)
        scale.save_json(target, data)
    else:
        files = _worker_files()
        for spec in files.values():
            gpu_files.load(spec, args.folder)
        args.output = args.output or SOURCE
        jobs = [(s, k, args.folder) for s, k in product(SEEDS, MODELS)]
        run(args, jobs, measure, **settings(files))
