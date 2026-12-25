"""Paired development curves for model size, experience diversity and training effort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from ..proposals import spec
from .drive import group
from .policy import load

CACHE = spec.CACHE.with_name("r12")
FOLDER = spec.ROOT.with_name("round-12")
CASES = ("small", "medium", "large", "repeat")
SEEDS = (1210, 1211, 1212)
WIDTH = dict(zip(CASES, (32, 64, 128, 64), strict=True))
POINTS = (1024, 2048, 4096)
STARTS = range(301000, 301016)


def configuration(case, seed):
    return {
        "seed": seed,
        "stream": seed + 2000,
        "width": WIDTH[case],
        "change": 40.0,
        "variety": 2,
        "lr": 0.002,
        "batch": 192,
        "steps": 48,
        "bound": 4.0,
        "layouts": "4x2,2x2,4x2,6x2",
        "updates": POINTS[-1],
        "reuse": 128 if case == "repeat" else 0,
    }


def directory(case, seed, root=CACHE):
    return root / "scale" / f"{case}-{seed}"


def train(resume):
    from .train import Recipe, fit

    for seed, case in product(SEEDS, CASES):
        recipe = Recipe(**configuration(case, seed))
        folder = directory(case, seed)
        if resume and all((folder / f"step-{k}.npz").is_file() for k in POINTS):
            read(case, seed, POINTS[-1])
            continue
        fit(recipe, folder, report=512, resume=resume)


def read(case, seed, step, root=CACHE):
    net, meta = load(directory(case, seed, root) / f"step-{step}.npz")
    if meta["step"] != step or any(meta["recipe"][k] != v for k, v in configuration(case, seed).items()):
        raise ValueError("Wrong size, random stream or training effort")
    return net, meta


def drive(params):
    case, seed, step, body, delay, root = params
    net, _ = read(case, seed, step, root)
    return group(net, body, STARTS, delay)


def measure(jobs, out, root=CACHE):
    tasks = list(product(CASES, SEEDS, POINTS, spec.MAIN, (0, 40), (root,)))
    with ProcessPoolExecutor(jobs) as pool:
        values = np.stack(list(pool.map(drive, tasks))).reshape(
            len(CASES), len(SEEDS), len(POINTS), len(spec.MAIN), 2, len(STARTS), 5
        )
    np.savez_compressed(
        out, values=values, starts=list(STARTS), seeds=SEEDS, bodies=spec.MAIN, cases=CASES, updates=POINTS
    )
    for name, v in zip(CASES, values, strict=True):
        print(name, v[..., 0].mean((2, 3, 4)).round(5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--root", type=Path, default=CACHE)
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    if args.train:
        train(args.resume)
    if args.out:
        measure(args.jobs, args.out, args.root)
