"""Measure the learned motor output directly on independent native physics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check, timing_check
from ..proposals.spec import BODIES, MAIN
from .policy import Stream, load


def group(net, name, seeds, delay, depth=1, *, length=250, **kwargs):
    bodies = [motion_check.body(name, seed) for seed in seeds]
    if delay:
        bodies = [timing_check.Delay(b, delay // 20) for b in bodies]
    controller = Stream(net, len(bodies[0].observation), bodies[0].motors, seeds)
    reward = np.zeros(len(bodies))
    records = []
    effort = []
    for _ in range(length):
        observations = np.stack([b.observation for b in bodies])
        commands = controller.step(observations, reward, depth=depth, **kwargs)
        reward = np.array([b.step(a, ticks=4) for b, a in zip(bodies, commands, strict=True)])
        records.append(reward)
        effort.append(np.square(commands).mean(1))
    readings = np.repeat(records, 4, axis=0)
    return np.stack(
        (
            readings.mean(0),
            readings[:250].mean(0),
            readings[500:].mean(0),
            [b.crashes for b in bodies],
            np.mean(effort, 0, dtype=np.float64),
        ),
        axis=-1,
    )


def check(item):
    path, name, delay, first, n, depth = item
    net, _ = load(path)
    return group(net, name, range(first, first + n), delay, depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--start", type=int, default=300000)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    bodies = BODIES if args.all else MAIN
    print("bodies", bodies)
    tasks = [(p, b, d, args.start, args.n, args.depth) for p, b, d in product(args.paths, bodies, (0, 40))]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = np.stack(list(pool.map(check, tasks))).reshape(len(args.paths), len(bodies), 2, args.n, -1)
    for p, values in zip(args.paths, rows, strict=True):
        scores = values[: len(MAIN)]
        print(
            p,
            "main",
            scores[..., 0].mean().round(5),
            "by delay",
            scores[..., 0].mean((0, 2)).round(3),
            "crashes",
            scores[..., 3].mean((1, 2)).round(2),
            "bodies",
            values[..., 0].mean((1, 2)).round(3),
            "early/late",
            scores[..., 1:3].mean((0, 1, 2)).round(3),
        )
    if args.out:
        np.savez_compressed(
            args.out, values=rows, paths=list(map(str, args.paths)), seeds=np.arange(args.start, args.start + args.n)
        )


if __name__ == "__main__":
    main()
