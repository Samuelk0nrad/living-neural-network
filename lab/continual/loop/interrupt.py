"""Keep steering after a brief cue and a physical shove. Only the evaluator sees the goal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from ..worlds import HOLDOUT, Batch
from .config import ONLINE
from .imagine import PathStream
from .policy import Stream, load
from .rhythm import Rhythm

ARMS = ("free", "opposite", "blind", "coast", "visible", "quiet", "replay")
FIELDS = ("score", "error", "drive", "calls")
GAPS = (4, 8, 16)
WARM = 14
RETURN = 12


def probe(net, seed, *, count=128, gap=8, online=False, kick=1.6, projections=None, full_rate=False):
    """Report the full trace from the cue to 960 ms after visibility returns.

    In the replay arm the actual body takes the kick. Its motors receive the
    commands of an identical unharmed twin, with identical private random
    draws. This isolates the benefit of responding to the motion sensors.
    Full rate fixes both calls per interval in the single-stream test.
    """
    if gap < 1 or kick < 0:
        raise ValueError("Invalid interruption")
    if full_rate and (not online or projections is not None):
        raise ValueError("Full rate requires a single online controller")
    rng = np.random.default_rng([seed, 638])
    template = Batch(rng, count, family=HOLDOUT, sensors=4, motors=2, ticks=2 if online else 4)
    indices = np.tile(np.arange(count), len(ARMS))
    body = template.fork(indices)
    seeds = list(range(seed, seed + count)) * len(ARMS)
    forced = np.ones(len(seeds), bool) if full_rate else None
    device = Rhythm(net, 4, 2, seeds) if online else None
    if projections is not None:
        if not online:
            raise ValueError("Projections require 40 ms motor updates")
        device = PathStream(net, 4, 2, seeds, **projections)
    agent = device.agent if online else Stream(net, 4, 2, seeds)
    feedback = np.zeros(len(indices))
    rows = {name: slice(i * count, (i + 1) * count) for i, name in enumerate(ARMS)}
    angle, direction = rng.uniform(-np.pi, np.pi, (2, count))
    offset = 0.48 * np.column_stack((np.cos(angle), np.sin(angle)))
    pulse = kick * np.column_stack((np.cos(direction), np.sin(direction)))
    records = []

    def readings(t, reward, mid=False):
        x, r = body.observation.copy(), reward.copy()
        if t == 0 and not mid:
            # One reading of the target. All histories and the actual target
            # match, while one arm receives the diametrically opposed cue.
            x[rows["opposite"], :2] *= -1
        elif (0 < t <= gap) or (t == 0 and mid):
            x[:, :2] = 0.0
            r.fill(0.0)
            x[rows["blind"]] = 0.0
            x[rows["visible"]] = body.observation[rows["visible"]]
            r[rows["visible"]] = reward[rows["visible"]]
        return x, r

    def send(u, t):
        if 1 <= t <= gap:
            u[rows["coast"]] = 0.0
            u[rows["replay"]] = u[rows["quiet"]]
            agent.issue(u)
        return body.step(u)

    for t in range(-WARM, gap + RETURN + 1):
        if t == 0:
            pos = body._x[0].reshape(len(ARMS), count, 2)
            if not np.all(pos == pos[0]):
                raise ValueError("Mismatched histories before the cue")
            body._goal = body._x[0] + offset[indices]
            body._observation = body._read()
        if t == 1:
            body._v[0] += pulse[indices]
            body._v[0, rows["quiet"]] -= pulse
            body._observation = body._read()
        x, r = readings(t, feedback)
        if online:
            first = device.start(x, r, requests=forced) if full_rate else device.start(x, r)
            early = send(first, t)
            second = device.middle(*readings(t, early, mid=True))
            late = send(second, t)
            if projections is not None:
                device.complete(late)
            # Do not let a masked intermediate packet contaminate the
            # evaluator's feedback when the target becomes visible again.
            feedback = np.where(device.elapsed == 0.5, late, 0.5 * (early + late))
            power = 0.5 * (first**2 + second**2).mean(1)
        else:
            u = agent.step(x, r)
            late = feedback = send(u, t)
            power = (u**2).mean(1)
        if t >= 0:
            error = np.linalg.norm(body._goal - body._x[0], axis=1)
            records.append(np.stack((late, error, power, agent.calls), -1))
    return np.stack(records, axis=1).reshape(len(ARMS), count, gap + 1 + RETURN, len(FIELDS))


def job(args):
    path, seed, count, gap = args
    net, meta = load(path)
    return probe(net, seed, count=count, gap=gap, online=meta["recipe"].get("clock") in ONLINE)


def measure(paths, seed, count, gaps, jobs):
    with ProcessPoolExecutor(jobs) as pool:
        traces = list(pool.map(job, product(paths, (seed,), (count,), gaps)))
    return {f"gap{gap}": np.stack(traces[i :: len(gaps)]) for i, gap in enumerate(gaps)}


def describe(traces, names, gaps):
    for gap in gaps:
        values = traces[f"gap{gap}"]
        for name, row in zip(names, values, strict=True):
            control = row[:, :, 1 : gap + 1, 0].mean((1, 2))
            recovery = row[:, :, gap + 1 :, 0].mean((1, 2))
            print(name, gap, "active", control.round(4), "recovery", recovery.round(4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--seed", type=int, default=305100)
    p.add_argument("--gaps", type=int, nargs="+", default=list(GAPS))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    traces = measure(args.paths, args.seed, args.count, args.gaps, args.jobs)
    names = [f"{p.parent.name}/{p.stem}" for p in args.paths]
    describe(traces, names, args.gaps)
    if args.out:
        np.savez_compressed(args.out, **traces, names=names, arms=ARMS, fields=FIELDS, seed=args.seed, gaps=args.gaps)
