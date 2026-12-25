"""One recurrent state receiving irregular observations between individual private steps.

The physical clock and the controller have different interfaces. The controller
receives only a real packet or one opportunity for a private step. Neither
interface exposes the time of the next packet or the running simulator.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check
from . import archive, cohort, exercises, streaming
from .compute import move
from .config import PACKETS
from .imagine import Futures

START = 316000
COUNT = 12
BLOCKS = 100
REPEATS = (1, 2, 3, 4)
METHODS = ("learned", "shuffled", "none", "all", "flat", "stale", "cleared")
FIELDS = ("score", "early", "late", "crashes", "private_steps", "private_rounds", "interrupted", "power")
CLOCKS = ("irregular", "regular")


class Controller:
    """Any new measurement immediately has priority at the next call boundary."""

    def __init__(self, net, sensors, motors, seeds, paths, *, latent, price=0.25):
        self.agent = Futures(net, sensors, motors, seeds, paths, prefix=True)
        self.latent = latent
        self.price = price

    def packet(self, x, feedback, elapsed):
        self.agent.receive(x, feedback, elapsed=elapsed, price=self.price)
        return self.agent.issue()

    def opportunity(self, mask=None):
        if self.agent.x is None:
            raise RuntimeError("No current observation")
        self.agent.project(mask, intervention="flat" if self.latent else "none")


def starts(group):
    if group not in (0, *REPEATS):
        raise ValueError("Unknown group of packet trials")
    first = START if not group else 324000 + COUNT * (group - 1)
    return range(first, first + COUNT)


def timeline(clock, blocks=BLOCKS, *, group=0):
    """Match physical duration. The uneven tape is independent of every action."""
    if blocks < 1:
        raise ValueError("Provide positive test duration")
    if clock == "regular":
        return np.full(5 * blocks, 2, dtype=int)
    if clock != "irregular":
        raise ValueError(clock)
    return np.random.default_rng(128757 + group).permutation(np.tile([1, 2, 3, 4], blocks))


def shuffled(gaps, calls, seeds):
    # Reassign an entire vector within equal opportunity counts. Preserve each
    # life's total steps, synchronized rounds, maximum depth and motor history
    # up to (but not after) the first changed computational opportunity.
    changed = calls.copy()
    for i, seed in enumerate(seeds):
        r = np.random.default_rng([seed, 128932])
        for gap in np.unique(gaps):
            idx = np.flatnonzero(gaps == gap)
            changed[idx, i] = calls[r.permutation(idx), i]
    return changed


def visit(net, body, seeds, lag, paths, latent, gaps, *, plan=None, change="none"):
    if lag not in archive.DELAYS or change not in ("none", "stale", "cleared"):
        raise ValueError("Unknown packet intervention or lag")
    gaps = np.asarray(gaps)
    if gaps.ndim != 1 or not len(gaps) or gaps.dtype.kind not in "iu" or not np.isin(gaps, (1, 2, 3, 4)).all():
        raise ValueError("Expected 1 to 4 elapsed ticks per packet")
    if plan is not None and (
        plan.shape != (len(gaps), len(seeds), paths)
        or plan.dtype.kind not in "iu"
        or (plan < 0).any()
        or (plan >= gaps[:, None, None]).any()
    ):
        raise ValueError("Invalid private schedule")
    if change != "none" and plan is None:
        raise ValueError("Hold the complete computation schedule fixed")
    worlds = [motion_check.body(body, s) for s in seeds]
    driver = Controller(net, len(worlds[0].observation), worlds[0].motors, seeds, paths, latent=latent)
    agent = driver.agent
    previous = 4
    delayed = [np.zeros_like(agent.u) for _ in range(lag // 20)]
    feedback = np.zeros(len(seeds))
    reports, energy, steps, cut = [], [], [], []
    for i, gap in enumerate(gaps):
        x = np.stack([w.observation for w in worlds])
        # These packets follow one or two real projections at a boundary
        # where at least one path had yet to exhaust the three-step cap.
        hit = np.zeros(len(seeds), bool)
        if i and previous in (2, 3):
            hit = agent.active.any(1)
            if change == "stale":
                x[hit], feedback[hit] = agent.x[hit, : agent.sensors], agent.r[hit]
            elif change == "cleared":
                agent.h[hit] = 0.0
        cut.append(hit)
        sent = driver.packet(x, feedback, previous / 4)
        scores = []
        for j in range(gap):
            if j:
                driver.opportunity(None if plan is None else plan[i] >= j)
            delayed.append(sent)
            scores.append(move(worlds, delayed.pop(0), 1))
        if not np.array_equal(sent, agent.u):
            raise ValueError("An in-flight projection changed an issued command")
        energy.extend([np.square(sent).mean(-1)] * gap)
        feedback = np.mean(scores, axis=0)
        reports.extend(scores)
        steps.append(agent.spent.copy())
        previous = gap
    calls = np.stack(steps)
    cuts = np.stack(cut)
    x = np.stack(reports)
    if plan is not None and not np.array_equal(plan, calls):
        raise ValueError("Unequal projection budgets")
    return np.stack(
        (
            x.mean(0),
            x[: max(1, len(x) // 4)].mean(0),
            x[len(x) // 2 :].mean(0),
            [w.crashes for w in worlds],
            calls.sum((0, 2)),
            calls.max(2).sum(0),
            cuts.sum(0),
            np.mean(energy, axis=0),
        ),
        -1,
    ), calls


def trial(job):
    root, key, body, seeds, lag, clock, group = job
    net, meta = exercises.model(key, root)
    cfg = meta["recipe"]
    if cfg["clock"] not in PACKETS:
        raise ValueError("Expected irregular packet training")
    latent = cfg["clock"] == "packets_latent"
    gaps = timeline(clock, group=group)

    def run(plan=None, method="none", blank=False):
        return visit(net, body, seeds, lag, cfg["fork"], latent or blank, gaps, plan=plan, change=method)

    base, calls = run()
    perm = shuffled(gaps, calls, seeds)
    full = np.broadcast_to(gaps[:, None, None] - 1, calls.shape)
    rows = [
        base,
        run(perm)[0],
        run(np.zeros_like(calls))[0],
        run(full)[0],
        base if latent else run(calls, blank=True)[0],
        run(calls, "stale")[0],
        run(calls, "cleared")[0],
    ]
    return np.stack(rows), calls.astype(np.uint8)


def validate(data, group=0):
    x = data["values"]
    shape = (len(METHODS), len(CLOCKS), len(streaming.MAIN), 2, COUNT, len(FIELDS))
    if (
        x.shape != shape
        or not np.isfinite(x).all()
        or (abs(x[..., :3]) > 1.00001).any()
        or not np.array_equal(data["methods"], METHODS)
        or not np.array_equal(data["fields"], FIELDS)
        or not np.array_equal(data["clocks"], CLOCKS)
        or not np.array_equal(data["bodies"], streaming.MAIN)
        or not np.array_equal(data["lags"], archive.DELAYS)
        or not np.array_equal(data["seeds"], starts(group))
        or data["paths"] not in (1, 3)
        or str(data["training"]) not in PACKETS
    ):
        raise ValueError("Wrong packet measurements")
    for j, key in enumerate(CLOCKS):
        gaps = timeline(key, group=group)
        calls = data[key]
        path_count = int(data["paths"])
        if (
            calls.dtype.kind not in "iu"
            or calls.shape != (len(streaming.MAIN), 2, len(gaps), COUNT, path_count)
            or (calls < 0).any()
            or (calls >= gaps[None, None, :, None, None]).any()
            or not np.array_equal(data["tape_" + key], gaps)
            or not np.array_equal(x[0, j, ..., 4], calls.sum((2, 4)))
            or not np.array_equal(x[0, j, ..., 5], calls.max(4).sum(2))
            or not np.all(x[0, j, ..., 4:6] == x[[1, 4, 5, 6], j, ..., 4:6])
            or not np.all(x[0, j, ..., 6] == x[[4, 5, 6], j, ..., 6])
            or np.any(x[2, j, ..., 4:7])
            or not np.all(x[3, j, ..., 4] == path_count * (gaps - 1).sum())
        ):
            raise ValueError("Invalid interrupted pathway budget")
    if data["training"] == "packets_latent" and not np.array_equal(x[0], x[4]):
        raise ValueError("Blanking an unused input changed the controller")


def measure(key, root, out, jobs, group=0):
    _, meta = exercises.model(key, root)
    cfg = meta["recipe"]
    seeds = starts(group)
    tasks = []
    for clock, b, lag in product(CLOCKS, streaming.MAIN, archive.DELAYS):
        chunk = 4 if b == "quad" else COUNT
        tasks.extend((root, key, b, seeds[i : i + chunk], lag, clock, group) for i in range(0, COUNT, chunk))
    tasks.sort(key=lambda t: t[2] != "quad")
    groups = {row: [] for row in product(CLOCKS, streaming.MAIN, archive.DELAYS)}
    with ProcessPoolExecutor(jobs) as pool:
        for (_, _, b, _, lag, c, _), result in zip(tasks, pool.map(trial, tasks), strict=True):
            groups[c, b, lag].append(result)
    rows, budgets = [], {}
    for clock in CLOCKS:

        def combine(col, clock=clock):
            blocks = [
                [np.concatenate([a[col] for a in groups[clock, b, d]], axis=1) for d in archive.DELAYS]
                for b in streaming.MAIN
            ]
            return np.array(blocks)

        rows.append(combine(0))
        budgets[clock] = combine(1)
        budgets["tape_" + clock] = timeline(clock, group=group)
    x = np.moveaxis(np.stack(rows), 3, 0)
    data = dict(
        values=x,
        methods=METHODS,
        fields=FIELDS,
        seeds=list(seeds),
        bodies=streaming.MAIN,
        training=cfg["clock"],
        paths=cfg["fork"],
        lags=archive.DELAYS,
        clocks=CLOCKS,
        source=archive.digest(exercises.checkpoint(key, root)),
        **budgets,
    )
    validate(data, group)
    archive.output(out, **data)
    for k, row in zip(METHODS, x, strict=True):
        print(k, row.mean((1, 2, 3)).round(5), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=cohort.CACHE)
    p.add_argument("--key", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--group", type=int, default=0, choices=(0, *REPEATS))
    args = p.parse_args()
    measure(args.key, args.root, args.out, args.jobs, args.group)
