"""Closed-loop control while the body continues moving. Measure the value of fresh sensor packets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check
from ..proposals.spec import MAIN
from .compute import even, move, shuffled
from .policy import load
from .rhythm import Rhythm

METHODS = ("learned", "shuffled", "even", "once", "twice", "stale", "repeat", "erased")
FIELDS = ("mean", "early", "late", "crashes", "power", "calls", "request", "revision")


def rollout(
    net, name, seeds, delay, *, price=0.25, schedule=None, evidence="fresh", length=250, keep="both", trace=None
):
    if delay not in (0, 40):
        raise ValueError("Expected ordinary or 40 ms delayed motors")
    if keep not in ("both", "command", "state", "neither") or (keep != "both" and evidence != "repeat"):
        raise ValueError("Individual effects can only be removed on private updates")
    if schedule is not None and (schedule.shape != (length, len(seeds)) or not np.isin(schedule, [1, 2]).all()):
        raise ValueError("Expected one or two calls in each physical interval")
    bodies = [motion_check.body(name, seed) for seed in seeds]
    scoring = int(length) if schedule is not None else None
    driver = Rhythm(net, len(bodies[0].observation), bodies[0].motors, seeds, price=price, score_intervals=scoring)
    pending = np.zeros_like(driver.agent.u)
    feedback = np.zeros(len(bodies))
    rewards, power, calls, requests, changes = [], [], [], [], []
    for t in range(length):
        x = np.stack([b.observation for b in bodies])
        first = driver.start(x, feedback, requests=(schedule[t] == 2) if schedule is not None else None)
        initial = move(bodies, pending if delay else first, 2)
        obs = np.stack([b.observation for b in bodies])
        # Evaluation only. Hold either consequence of a private call fixed.
        # The next real receipt replaces all temporary readout coordinates.
        old = driver.agent.h.copy() if keep in ("command", "neither") else None
        second = driver.middle(obs, initial, evidence=evidence)
        if old is not None:
            driver.agent.h = old
        if keep in ("state", "neither"):
            second = driver.agent.issue(first)
        last = move(bodies, first if delay else second, 2)
        pending = second
        mean, feedback = driver.complete(last)
        rewards.append(mean)
        power.append(0.5 * (first**2 + second**2).mean(1))
        changes.append(np.abs(second - first).mean(1))
        calls.append(driver.agent.calls.copy())
        requests.append(driver.probability)
        if trace is not None:
            trace.observe(t + 1, first, second, mean, calls[-1])
            if t + 1 in trace.windows:
                trace.save(t + 1, _scores(rewards, power, calls, requests, changes, bodies))
    return _scores(rewards, power, calls, requests, changes, bodies), np.asarray(calls)


def _scores(rewards, power, calls, requests, changes, bodies):
    r = np.repeat(rewards, 4, axis=0)
    return np.stack(
        (
            r.mean(0),
            r[:250].mean(0),
            r[len(r) // 2 :].mean(0),
            [b.crashes for b in bodies],
            np.mean(power, 0, dtype=np.float64),
            np.mean(calls, 0),
            np.mean(requests, 0, dtype=np.float64),
            np.mean(changes, 0, dtype=np.float64),
        ),
        -1,
    )


def compare(net, name, seeds, delay, *, price=0.25, length=250, methods=METHODS):
    learned, budget = rollout(net, name, seeds, delay, price=price, length=length)
    rows = []
    for method in methods:
        if method == "learned":
            rows.append(learned)
            continue
        if method == "shuffled":
            schedule = shuffled(budget, seeds)
        elif method == "even":
            schedule = even(budget)
        elif method in ("once", "twice"):
            schedule = np.full_like(budget, 1 if method == "once" else 2)
        else:
            schedule = budget
        evidence = method if method in ("stale", "repeat", "erased") else "fresh"
        record, actual = rollout(
            net, name, seeds, delay, price=price, length=length, schedule=schedule, evidence=evidence
        )
        if not np.array_equal(actual, schedule):
            raise ValueError("Skipped or surplus call")
        if method not in ("once", "twice") and not np.array_equal(schedule.sum(0), budget.sum(0)):
            raise ValueError("Unmatched compute")
        rows.append(record)
    return np.stack(rows), budget


def task(item):
    path, name, seeds, delay, price, methods = item
    return compare(load(path)[0], name, seeds, delay, price=price, methods=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--start", type=int, default=300100)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--price", type=float, default=0.25)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    seeds = range(args.start, args.start + args.n)
    tasks = [(args.path, b, seeds, d, args.price, args.methods) for b, d in product(MAIN, (0, 40))]
    with ProcessPoolExecutor(args.jobs) as pool:
        x, c = map(np.stack, zip(*pool.map(task, tasks), strict=True))
    values = x.reshape(len(MAIN), 2, len(args.methods), args.n, -1)
    if args.out:
        np.savez_compressed(
            args.out,
            values=values,
            budget=c.reshape(len(MAIN), 2, 250, args.n),
            methods=args.methods,
            seeds=list(seeds),
            bodies=MAIN,
            fields=FIELDS,
            price=args.price,
        )
    for method, row in zip(args.methods, values.transpose(2, 0, 1, 3, 4), strict=True):
        print(method, row.mean((0, 1, 2)).round(5), row[..., 0].mean((1, 2)).round(3))


if __name__ == "__main__":
    main()
