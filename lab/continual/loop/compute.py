"""Spend extra recurrent calls with fixed, learned and cost-matched schedules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check, timing_check
from ..proposals.spec import MAIN
from .policy import Stream, load

FIELDS = ("reward", "late", "crashes", "calls", "request", "revision")
PAIRED = ("learned", "shuffled", "even")
FRESH = ("hold", "repeat", "stale", "fresh", "erased")


def shuffled(schedule, seeds):
    return np.stack(
        [np.random.default_rng([s, 120819]).permutation(t) for s, t in zip(seeds, schedule.T, strict=True)], 1
    )


def even(schedule):
    """Spread each life's exact number of updates as evenly as possible in time."""
    total = schedule.sum(0)
    return np.diff(np.arange(len(schedule) + 1)[:, None] * total // len(schedule), axis=0)


def move(bodies, commands, ticks):
    return np.array([b.step(a, ticks=ticks) for b, a in zip(bodies, commands, strict=True)])


def wait(bodies, pending, commands, calls):
    """Charge one real physics tick per extra pass with the last command held."""

    def delayed(b, previous, command, ticks):
        if not ticks:
            return b.step(command, ticks=4)
        start = b.step(previous, ticks=ticks)
        return (ticks * start + (4 - ticks) * b.step(command, ticks=4 - ticks)) / 4

    return np.array([delayed(b, p, a, int(c - 1)) for b, p, a, c in zip(bodies, pending, commands, calls, strict=True)])


def visit(net, body, seeds, method, *, depth=2, price=0.25, delay=0, schedule=None, length=250, charge=False):
    """First six fields are life-level summaries. The schedule carries only call counts."""
    if method not in (*PAIRED, *FRESH, "fixed", "reset", "silent", "blind"):
        raise ValueError(method)
    if charge and (delay or depth > 4 or method in FRESH):
        raise ValueError("The timed wait test requires one to four calls with no other delay")
    if method in FRESH and delay:
        raise ValueError("Half-interval test uses ordinary motors")
    if method in ("shuffled", "even") and (
        schedule is None
        or schedule.shape != (length, len(seeds))
        or schedule.dtype.kind not in "iu"
        or schedule.max() > depth
        or schedule.min() < 1
    ):
        raise ValueError("Need a valid cost-matched schedule")
    bodies = [motion_check.body(body, s) for s in seeds]
    if delay:
        bodies = [timing_check.Delay(b, delay // 20) for b in bodies]
    controller = Stream(net, len(bodies[0].observation), bodies[0].motors, seeds)
    reward = np.zeros(len(seeds))
    calls, changes, requests, metrics = [], [], [], []
    for t in range(length):
        x = np.stack([b.observation for b in bodies])
        previous = controller.u
        if method == "reset":
            controller.h.fill(0)
        z = np.zeros_like(previous) if method == "silent" else None
        before = np.zeros_like(reward) if method == "blind" else reward
        midpoint = method in ("fresh", "stale", "erased")
        first = controller.receive(x, before, price=price, noise=z, elapsed=0.5 if midpoint and t else 1.0)
        requests.append(controller.request())
        if method in FRESH:
            initial = move(bodies, controller.issue(), 2)
            if method == "repeat":
                controller.revise()
            elif method in ("fresh", "stale", "erased"):
                if method == "erased":
                    controller.h.fill(0)
                sensor = np.stack([b.observation for b in bodies])
                controller.receive(
                    sensor if method != "stale" else x,
                    initial if method != "stale" else before,
                    price=price,
                    elapsed=0.5,
                    noise=controller.noise,
                )
            final = controller.issue()
            second = move(bodies, final, 2)
            reward = 0.5 * (initial + second)
            # The next sensor packet covers just the last half of the interval
            # when a reading was delivered at the midpoint.
            feedback = second if midpoint else reward
            calls.append(np.full(len(seeds), 1 if method == "hold" else 2))
        else:
            if method == "learned":
                controller.allocate(depth)
            elif method in ("shuffled", "even"):
                for k in range(1, depth):
                    rows = np.flatnonzero(schedule[t] > k)
                    if len(rows):
                        controller.revise(rows)
            else:
                for _ in range(1, depth):
                    controller.revise()
            final = controller.issue()
            calls.append(controller.calls)
            reward = wait(bodies, previous, final, controller.calls) if charge else move(bodies, final, 4)
            feedback = reward
        metrics.append(reward)
        changes.append(np.abs(final - first).mean(1))
        reward = feedback
    values = np.stack(
        (
            np.mean(metrics, 0),
            np.mean(metrics[length // 2 :], 0),
            [b.crashes for b in bodies],
            np.mean(calls, 0),
            np.mean(requests, 0, dtype=np.float64),
            np.mean(changes, 0, dtype=np.float64),
        ),
        axis=-1,
    )
    return values, np.asarray(calls)


def compare(net, body, seeds, *, depth, price, delay=0, charge=False, length=250):
    settings = {"depth": depth, "price": price, "delay": delay, "charge": charge, "length": length}
    policy, calls = visit(net, body, seeds, "learned", **settings)
    rows = [policy]
    for name, budgets in (("shuffled", shuffled(calls, seeds)), ("even", even(calls))):
        values, actual = visit(net, body, seeds, name, schedule=budgets, **settings)
        if not np.array_equal(actual, budgets) or not np.array_equal(calls.sum(0), actual.sum(0)):
            raise ValueError("Budget changed")
        rows.append(values)
    for k in range(1, depth + 1):
        values, _ = visit(net, body, seeds, "fixed", **{**settings, "depth": k})
        rows.append(values)
    return np.stack(rows), calls


def run(task):
    path, body, seeds, depth, price, delay, study = task
    net, _ = load(path)
    if study == "new":
        return np.stack([visit(net, body, seeds, k, price=price)[0] for k in FRESH])
    return compare(net, body, seeds, depth=depth, price=price, delay=delay, charge=study == "wait")[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--start", type=int, default=300100)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--price", type=float, default=0.25)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--study", choices=("static", "new", "wait"), default="static")
    args = parser.parse_args()
    seeds = range(args.start, args.start + args.n)
    delays = (0, 40) if args.study == "static" else (0,)
    tasks = [(args.path, b, seeds, args.depth, args.price, d, args.study) for b, d in product(MAIN, delays)]
    methods = FRESH if args.study == "new" else (*PAIRED, *(f"fixed-{k + 1}" for k in range(args.depth)))
    with ProcessPoolExecutor(args.jobs) as pool:
        values = np.stack(list(pool.map(run, tasks))).reshape(len(MAIN), len(delays), len(methods), args.n, -1)
    if args.out:
        np.savez_compressed(
            args.out,
            values=values,
            methods=methods,
            seeds=list(seeds),
            bodies=MAIN,
            delays=delays,
            fields=FIELDS,
            price=args.price,
        )
    for m, row in zip(methods, values.transpose(2, 0, 1, 3, 4), strict=True):
        print(m, row.mean((0, 1, 2)).round(5), row[..., 0].mean((1, 2)).round(3))


if __name__ == "__main__":
    main()
