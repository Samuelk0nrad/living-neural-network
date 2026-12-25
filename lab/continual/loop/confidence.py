"""Measure prospective self-estimates on actual native visits and private one-action forks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check, timing_check
from ..proposals.spec import MAIN
from .policy import Stream, load, sigmoid

CHECKS = (0, 3, 8, 16, 32, 63, 125, 224)
ALTERNATIVES = 6
FIELDS = (
    "previous",
    "self",
    "probability",
    "calls",
    "request",
    "predicted",
    "absolute",
    "actual",
    "movement_error",
    "movement_size",
)
TRIALS = ("other_forecast", "other_actual")


def audit(net, body, seed, delay, *, depth, adaptive, price):
    world = motion_check.body(body, seed)
    if delay:
        world = timing_check.Delay(world, delay // 20)
    rng = np.random.default_rng([seed, 120329])
    agent = Stream(net, len(world.observation), world.motors, [seed])
    reward = 0.0
    records, options = [], []
    for t in range(CHECKS[-1] + 1):
        x = world.observation
        agent.receive(x[None], [reward], price=price)
        request = agent.request()[0]
        if adaptive:
            agent.allocate(depth)
        else:
            for _ in range(1, depth):
                agent.revise()
        action = agent.issue()
        if t in CHECKS:
            # Commit every prediction before running even a single copy.
            own, probability = agent.out[0, :, :, 5:7].mean((0, 1))
            delta, estimate, error = agent.forecast(action)
            alternatives = rng.uniform(-1.0, 1.0, (ALTERNATIVES, world.motors)).astype(np.float32)
            expected = [agent.forecast(a[None])[1][0] for a in alternatives]
            measured = [deepcopy(world).step(a, ticks=4) for a in alternatives]
            options.append(np.stack((expected, measured), axis=1))
        after = world.step(action[0], ticks=4)
        if t in CHECKS:
            change = world.observation - x
            records.append(
                [
                    reward,
                    reward + float(own) / 5,
                    sigmoid(probability),
                    agent.calls[0],
                    request,
                    estimate[0],
                    error[0],
                    after,
                    np.abs(change - delta[0]).mean(),
                    np.abs(change).mean(),
                ]
            )
        reward = after
    return np.array(records), np.array(options)


def metrics(data, other):
    """Eagerly report all states, including ties. Ties count as half a win."""
    previous, own, p, calls, request, prediction, uncertainty, actual, motion_miss, motion_size = np.moveaxis(
        data, -1, 0
    )
    forecast, alternative = np.moveaxis(other, -1, 0)
    y = 0.5 + 0.5 * np.sign(actual[..., None] - alternative)
    estimated = np.concatenate((prediction[..., None], forecast), axis=-1)
    value = np.concatenate((actual[..., None], alternative), axis=-1)
    picked = np.take_along_axis(value, estimated.argmax(-1, keepdims=True), axis=-1)[..., 0]
    miss = np.abs(prediction - actual)
    # Retain life-level values for paired inference over independent blocks.
    return {
        "p": p,
        "wins": y.mean(-1),
        "brier": ((p[..., None] - y) ** 2).mean(-1),
        "uncertainty": uncertainty,
        "miss": miss,
        "self_miss": np.abs(actual - own),
        "previous_miss": np.abs(actual - previous),
        "motion_miss": motion_miss,
        "motion_size": motion_size,
        "error_mse": (uncertainty - miss) ** 2,
        "gap": value.max(-1) - actual,
        "picked": picked - actual,
        "advantage": actual - alternative.mean(-1),
        "calls": calls,
        "request": request,
    }


def reliability(values, truth, bins):
    # Fixed bins keep empty regions visible and avoid data-dependent cutoffs.
    index = np.searchsorted(bins, values, side="right")
    rows = []
    for i in range(len(bins) + 1):
        mask = index == i
        n = int(mask.sum())
        if n:
            rows.append((i, n, float(values[mask].mean()), float(truth[mask].mean())))
    return rows


def task(args):
    path, body, seed, delay, depth, adaptive, price = args
    return audit(load(path)[0], body, seed, delay, depth=depth, adaptive=adaptive, price=price)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--start", type=int, default=300100)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--price", type=float, default=0.25)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    seeds = range(args.start, args.start + args.n)
    tasks = [(args.path, b, s, d, args.depth, not args.fixed, args.price) for b, d, s in product(MAIN, (0, 40), seeds)]
    with ProcessPoolExecutor(args.jobs) as pool:
        x, y = map(np.stack, zip(*pool.map(task, tasks), strict=True))
    data = x.reshape(len(MAIN), 2, args.n, len(CHECKS), len(FIELDS))
    options = y.reshape(*data.shape[:-1], ALTERNATIVES, 2)
    if args.out:
        np.savez_compressed(
            args.out, data=data, options=options, bodies=MAIN, seeds=list(seeds), checks=CHECKS, fields=FIELDS
        )
    rows = metrics(data, options)
    for k, v in rows.items():
        print(k, round(v.mean(), 6), v.mean((1, 2, 3)).round(3))
    print("probability", reliability(rows["p"], rows["wins"], np.arange(0.1, 1, 0.1)))
    print("error", reliability(rows["uncertainty"], rows["miss"], [0.01, 0.03, 0.05, 0.1, 0.2, 0.4]))


if __name__ == "__main__":
    main()
