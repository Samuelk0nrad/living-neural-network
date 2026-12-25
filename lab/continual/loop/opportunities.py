"""What is one optional update worth when the body keeps moving?

The probe holds the first motor command fixed. It intervenes on one request,
then lets each copy choose all later commands and all later requests. Only
the evaluator ever sees a pair of outcomes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check
from ..proposals.spec import MAIN
from . import archive, cohort, exercises, streaming
from .compute import move
from .config import ONLINE
from .policy import sigmoid
from .rhythm import Rhythm

START = 306000
PRICES = (0.0, 0.25, 1.0)
COST = 0.02
HORIZON = 4
CHECKS = (0, 1, 3, 7, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 246)
FIELDS = ("request", "taken", "gross", "added_calls", "net", "first_cycle")
METHODS = ("learned", "shuffled", "even", "once", "twice")
PRICE_FIELDS = ("request", "logit", "motor_change")


def finish(driver, worlds, delay, early, *, evidence="fresh"):
    second = driver.middle(np.stack([w.observation for w in worlds]), early, evidence=evidence)
    last = move(worlds, driver.first if delay else second, 2)
    return second, *driver.complete(last)


def fork(driver, worlds, delay, early, use, *, horizon=HORIZON, evidence="fresh", first_evidence=None):
    """Begin immediately before a possible new reading. The next requests
    use matched uniforms even when the intervened request differs.
    """
    if horizon < 1 or delay not in (0, 40):
        raise ValueError("Invalid physical horizon or motor delay")
    actor = deepcopy(driver, {id(driver.agent.net): driver.agent.net})
    copies = deepcopy(worlds)
    actor.requested.fill(use)
    actions, reward, feedback = finish(
        actor, copies, delay, early, evidence=evidence if first_evidence is None else first_evidence
    )
    spent = actor.requested.astype(int)
    total = reward.copy()
    for _ in range(1, horizon):
        first = actor.start(np.stack([w.observation for w in copies]), feedback)
        midway = move(copies, actions if delay else first, 2)
        actions, score, feedback = finish(actor, copies, delay, midway, evidence=evidence)
        total += score
        spent += actor.requested
    return total, spent, reward


def prices(driver, previous, x):
    """Reprice one packet, keeping its entire earlier physical life fixed."""
    h, last_x, last_r, u = previous
    a = driver.agent
    x = x.astype(np.float32)
    dx = np.zeros_like(x) if last_x is None else x - last_x
    rows = []
    for price in PRICES:
        hidden, out = a.net.advance(h, x, dx, a.r, a.r - last_r, u, a.noise, driver.elapsed[:, None, None], price)
        if price == driver.price and not np.array_equal(hidden, a.h):
            raise ValueError("Repricing changed the control state")
        logit = out[..., 4].mean((1, 2))
        rows.append(np.stack((sigmoid(logit), logit, np.abs(a.net.motor(out) - driver.first).mean(1)), -1))
    return np.stack(rows, 1)


def probe(
    net,
    body,
    seeds,
    delay,
    price,
    *,
    checks=CHECKS,
    horizon=HORIZON,
    reprice=False,
    evidence="fresh",
    compare_private=False,
):
    if (
        delay not in (0, 40)
        or not checks
        or tuple(sorted(set(checks))) != checks
        or min(checks) < 0
        or not 0 <= price <= 1
        or not horizon >= 1
        or (compare_private and (reprice or evidence != "fresh"))
    ):
        raise ValueError("Invalid intervention design")
    worlds = [motion_check.body(body, s) for s in seeds]
    driver = Rhythm(net, len(worlds[0].observation), worlds[0].motors, seeds, price=price)
    pending = np.zeros_like(driver.agent.u)
    feedback = np.zeros(len(seeds))
    rows = []
    for t in range(checks[-1] + 1):
        x = np.stack([w.observation for w in worlds])
        a = driver.agent
        previous = a.h, a.x, a.r, a.u
        first = driver.start(x, feedback)
        early = move(worlds, pending if delay else first, 2)
        if reprice and t in checks:
            rows.append(prices(driver, previous, x))
        elif t in checks:
            a, b = (
                fork(driver, worlds, delay, early, flag, horizon=horizon, evidence=evidence) for flag in (True, False)
            )
            gross, extra, now = (u - v for u, v in zip(a, b, strict=True))
            fields = (driver.probability, driver.requested, gross, extra, gross - COST * price * extra, now)
            if compare_private:
                # Only the current grant changes. All subsequent requests
                # can obtain fresh evidence again in all three worlds.
                private = fork(driver, worlds, delay, early, True, horizon=horizon, first_evidence="repeat")
                gain, calls, immediate = (u - v for u, v in zip(private, b, strict=True))
                logit = driver.agent.out[..., 4].mean((1, 2))
                fields += (logit, gain, calls, gain - COST * price * calls, immediate)
            rows.append(np.stack(fields, -1))
        pending, _, feedback = finish(driver, worlds, delay, early, evidence=evidence)
    return np.stack(rows, 1)


def visit(task):
    path, body, delay, price, seeds = task
    net, meta = streaming.load(path)
    if meta["recipe"]["clock"] not in ONLINE or meta["recipe"]["cost"] != COST:
        raise ValueError("Expected the online reward and cost definition")
    x = probe(net, body, seeds, delay, price)
    records, calls = streaming.compare(net, body, seeds, delay, price=price, methods=METHODS)
    if not np.array_equal(calls[list(CHECKS)].T - 1, x[..., 1]):
        raise ValueError("Probe changed the life under observation")
    return x, records.swapaxes(0, 1)


def at_price(task):
    path, body, delay, seeds = task
    net, meta = streaming.load(path)
    if meta["recipe"]["clock"] not in ONLINE:
        raise ValueError("Only online checkpoints support this timing intervention")
    return probe(net, body, seeds, delay, 0.25, reprice=True)


def fixed_histories(key, root, out, jobs, count=16):
    path = exercises.checkpoint(key, root)
    seeds = range(START, START + count)
    tasks = product((path,), MAIN, archive.DELAYS, (seeds,))
    with ProcessPoolExecutor(jobs) as pool:
        rows = np.stack(list(pool.map(at_price, tasks)))
    values = rows.reshape(len(MAIN), 2, count, len(CHECKS), len(PRICES), len(PRICE_FIELDS))
    archive.output(
        out,
        values=values,
        prices=PRICES,
        seeds=list(seeds),
        bodies=MAIN,
        delays=archive.DELAYS,
        fields=PRICE_FIELDS,
        key=key,
        source=archive.digest(path),
        checks=CHECKS,
    )
    print(key, "same history", values.mean((0, 1, 2, 3), dtype=float).round(7))


def measure(key, root, out, jobs, *, count=16):
    path = exercises.checkpoint(key, root)
    seeds = range(START, START + count)
    schedule = list(product(PRICES, MAIN, (0, 40)))
    groups = {item: [] for item in schedule}
    tasks = []
    for price, body, delay in sorted(schedule, key=lambda k: k[1] != "quad"):
        step = 4 if body == "quad" else count
        tasks.extend((path, body, delay, price, seeds[j : j + step]) for j in range(0, count, step))
    with ProcessPoolExecutor(jobs) as pool:
        for (_, body, delay, price, _), result in zip(tasks, pool.map(visit, tasks), strict=True):
            groups[price, body, delay].append(result)

    def cube(col):
        x = np.stack([np.concatenate([a[col] for a in records]) for records in groups.values()])
        return x.reshape(len(PRICES), len(MAIN), 2, count, *x.shape[2:])

    x, y = cube(0), cube(1)
    archive.output(
        out,
        values=x,
        control=y,
        prices=PRICES,
        seeds=list(seeds),
        bodies=MAIN,
        delays=archive.DELAYS,
        methods=METHODS,
        fields=FIELDS,
        metrics=streaming.FIELDS,
        key=key,
        source=archive.digest(path),
        checks=CHECKS,
        horizon=HORIZON,
        cost=COST,
    )
    for price, r, v in zip(PRICES, x, y, strict=True):
        print(
            key,
            price,
            "physical",
            v[..., 0].mean((0, 1, 2)).round(5),
            "requests",
            v[..., 0, 6].mean().round(5),
            "gain",
            r[..., 4].mean().round(6),
            "low/high",
            by_request(r).round(6),
            flush=True,
        )


def by_request(rows):
    """Average over strata after ranking *within* body, lag and price."""
    p = rows[..., 0].reshape(*rows.shape[:-3], -1)
    y = rows[..., 4].reshape(p.shape)
    # Split ties fractionally. Equal probabilities carry no ordering evidence.
    cutoff = np.median(p, axis=-1, keepdims=True)
    lo, eq = p < cutoff, p == cutoff
    weight = lo + eq * ((p.shape[-1] / 2 - lo.sum(-1, keepdims=True)) / np.maximum(1, eq.sum(-1, keepdims=True)))
    return 2 * np.array([(y * weight).mean(), (y * (1 - weight)).mean()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys", nargs="+")
    p.add_argument("--root", type=Path, default=cohort.CACHE)
    p.add_argument("--out", type=Path, default=cohort.CACHE)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--reprice", action="store_true")
    args = p.parse_args()
    for key in args.keys:
        if args.reprice:
            fixed_histories(key, args.root, args.out / f"{key}-reprice.npz", args.jobs, count=args.n)
        else:
            measure(key, args.root, args.out / f"{key}-opportunities.npz", args.jobs, count=args.n)
