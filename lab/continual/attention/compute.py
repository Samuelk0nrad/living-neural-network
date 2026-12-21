"""Compare training schedules matched on approximate GPU time, independently of selection."""

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

from .. import selection
from ..run import run
from . import motion, scale, trust

OUTPUT = trust.CACHE / "compute"
SOURCE = trust.FOLDER / "data/compute.json"
CASES = tuple(k for k, (g, _) in scale.CASES.items() if g in scale.SIZES)
TARGET = 4.0
RULE = "adaptive"
KEYS = tuple(product(CASES, selection.INITS))


def order():
    rng = np.random.default_rng(7314)
    return [(str(k), i) for i in selection.INITS for k in rng.permutation(CASES)]


def updates(times):
    samples = {k: [] for k in CASES}
    seen = set()
    for r in times:
        k = r["case"]
        if k not in CASES:
            continue
        key = k, r["init"]
        if key in seen or not 0 < r["train_s"] < np.inf:
            raise ValueError("Invalid training time")
        seen.add(key)
        samples[k].append(r["train_s"])
    if seen != set(KEYS):
        raise ValueError("Need all six complete GPU fits per setting")
    lengths = {k: min(motion.UPDATES, 16 * round(motion.UPDATES * TARGET / median(v) / 16)) for k, v in samples.items()}
    if min(lengths.values()) == 0:
        raise ValueError("Training budget too small")
    return lengths


def collect(folder, suffix):
    return [json.loads(motion.checkpoint(folder, k, i).with_suffix(suffix).read_text()) for k, i in KEYS]


def train(folder, steps):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for time matching")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    print("Matching optimization time at", TARGET, "s", steps, flush=True)
    seed = None
    for case, i in order():
        if seed != i:
            seed = i
            data, hashes = scale.prepare(i)
        scale.fit(i, case, folder, data, hashes, updates=steps[case])


def settings(steps):
    return {
        **scale.settings(),
        "cases": {k: scale.CASES[k] for k in CASES},
        "rules": [RULE],
        "updates": steps,
        "target_s": TARGET,
        "order": order(),
    }


def evaluate(args, steps):
    rows = collect(args.folder, ".json")
    for row, (k, i) in zip(rows, KEYS, strict=True):
        scale.verify_row(row, i, k, motion.checkpoint(args.folder, k, i), updates=steps[k])
    times = collect(args.folder, ".times.json")
    tasks = [(i, k, RULE, args.folder, args.resume, steps[k]) for k, i in KEYS]
    run(args, tasks, scale.measure, training=rows, times=times, **settings(steps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--times", type=Path, help="Use local full-schedule timing records instead of published ones")
    parser.add_argument("--output", type=Path, default=trust.CACHE / "compute.json")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Reuse verified evaluation records")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--train-only", action="store_true")
    phase.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    prior = collect(args.times, ".times.json") if args.times else json.loads(scale.TIMES.read_text())
    steps = updates(prior)
    if args.resume and not args.evaluate_only:
        parser.error("--resume requires --evaluate-only")
    if not args.evaluate_only:
        train(args.folder, steps)
    if not args.train_only:
        evaluate(args, steps)
