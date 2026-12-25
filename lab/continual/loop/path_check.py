"""Within-weight tests of more simultaneous proposals and more recurrent updates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check, timing_check
from ..proposals.spec import MAIN
from . import compute, confidence, policy
from .paths import Paths

BUDGETS = ("learned", "shuffled", "even", "scramble", "1x1", "1x2", "1x3", "3x1", "2x3", "3x2", "3x3", "1x6", "1x9")
FIELDS = ("mean", "early", "late", "crashes", "calls", "path_updates", "revision")
PROBE = ("forecast", "actual", "attention", "after_attention", "distance", "dispersion", "initial", "revised")


def apply(agent, schedule, t, *, scramble=False):
    for depth in range(1, int(schedule[t].max())):
        rows = np.flatnonzero(schedule[t] > depth)
        if scramble:
            # The same set of proposed actions goes to different path
            # histories. Actual motor feedback and readings remain intact.
            u = np.roll(agent.candidates(rows), 1, axis=1)
            h, out = agent._trial(np.repeat(u, agent.sensors, axis=1), rows)
            agent.h[rows], agent.out[rows] = h, out
            agent.proposal[rows] = agent.net.motor(out)
            agent.calls[rows] += 1
        else:
            agent.revise(rows)


def probe(agent, bodies):
    """Fork before any command. The controller never gets these measurements."""
    candidates = agent.candidates()
    _, out, estimate = agent.alternatives()
    before = agent.influence().mean(2)
    after = policy.softmax(out[..., 7], 1).reshape(len(bodies), agent.paths, agent.sensors, -1).sum(2).mean(2)
    difference = np.abs(candidates - agent.proposal[:, None]).mean(-1)
    actual = np.stack([compute.move(deepcopy(bodies), cmd, 4) for cmd in candidates.transpose(1, 0, 2)], 1)
    initial = compute.move(deepcopy(bodies), agent.proposal, 4)
    revised = compute.move(deepcopy(bodies), agent.net.motor(out), 4)
    dispersion = np.abs(candidates[:, :, None] - candidates[:, None, :]).mean(-1).sum(-1) / max(agent.paths - 1, 1)
    return np.stack(
        (
            estimate,
            actual,
            before,
            after,
            difference,
            dispersion,
            np.broadcast_to(initial[:, None], actual.shape),
            np.broadcast_to(revised[:, None], actual.shape),
        ),
        -1,
    )


def visit(
    net,
    body,
    seeds,
    delay,
    paths,
    depth,
    *,
    length=250,
    schedule=None,
    adaptive=False,
    price=0.25,
    measure=False,
    scramble=False,
    charge=False,
):
    if charge and (depth > 4 or delay):
        raise ValueError("Invalid time charge")
    if schedule is not None and (
        schedule.shape != (length, len(seeds)) or (schedule < 1).any() or (schedule > depth).any()
    ):
        raise ValueError("Invalid path schedule")
    bodies = [motion_check.body(body, s) for s in seeds]
    if delay:
        bodies = [timing_check.Delay(b, delay // 20) for b in bodies]
    agent = Paths(net, len(bodies[0].observation), bodies[0].motors, seeds, paths)
    rewards, calls, change, estimates = [], [], [], []
    feedback = np.zeros(len(seeds))
    for t in range(length):
        first = agent.receive(np.stack([b.observation for b in bodies]), feedback, price=price)
        if t in confidence.CHECKS and measure:
            estimates.append(probe(agent, bodies))
        if adaptive:
            agent.allocate(depth)
        elif schedule is not None:
            apply(agent, schedule, t, scramble=scramble)
        else:
            for _ in range(1, depth):
                agent.revise()
        previous = agent.u
        command = agent.issue()
        feedback = compute.wait(bodies, previous, command, agent.calls) if charge else compute.move(bodies, command, 4)
        rewards.append(feedback)
        change.append(np.abs(command - first).mean(-1))
        calls.append(agent.calls)
    r = np.repeat(rewards, 4, 0)
    mean = np.mean(calls, 0)
    result = np.stack(
        (
            r.mean(0),
            r[: len(r) // 4].mean(0),
            r[len(r) // 2 :].mean(0),
            [b.crashes for b in bodies],
            mean,
            mean * paths,
            np.mean(change, 0, dtype=np.float64),
        ),
        -1,
    )
    return result, np.stack(calls), np.array(estimates)


def trial(job):
    path, b, seeds, d, methods, charge, length = job
    net, meta = policy.load(path)
    cfg = meta["recipe"]
    k, n = cfg["fork"], cfg["depth"]
    first, schedule, evidence = visit(
        net, b, seeds, d, k, n, adaptive=True, measure=not charge, charge=charge, length=length
    )
    rows = []
    for name in methods:
        if name == "learned":
            rows.append(first)
        elif name in ("shuffled", "even", "scramble"):
            plan = (
                compute.shuffled(schedule, seeds)
                if name == "shuffled"
                else compute.even(schedule)
                if name == "even"
                else schedule
            )
            r, actual, _ = visit(
                net, b, seeds, d, k, n, schedule=plan, scramble=name == "scramble", charge=charge, length=length
            )
            if not np.array_equal(plan, actual) or not np.array_equal(schedule.sum(0), actual.sum(0)):
                raise ValueError("Unmatched path budgets")
            rows.append(r)
        else:
            width, depth = map(int, name.split("x"))
            rows.append(visit(net, b, seeds, d, width, depth, charge=charge, length=length)[0])
    return np.stack(rows), schedule, evidence


def run(path, seeds, methods, jobs, out, *, charge=False, length=250, bodies=MAIN):
    delays = (0,) if charge else (0, 40)
    tasks = [(path, b, seeds, d, methods, charge, length) for b, d in product(bodies, delays)]
    with ProcessPoolExecutor(jobs) as pool:
        x, budget, evidence = map(np.stack, zip(*pool.map(trial, tasks), strict=True))

    def reshape(x):
        return x.reshape(len(bodies), len(delays), *x.shape[1:])

    x = np.moveaxis(reshape(x), 2, 0)
    if out:
        np.savez_compressed(
            out,
            values=x,
            bodies=bodies,
            methods=methods,
            fields=FIELDS,
            seeds=list(seeds),
            checks=confidence.CHECKS,
            delays=delays,
            budget=reshape(budget),
            evidence=reshape(evidence),
            probe=PROBE,
            charged=charge,
        )
    for name, row in zip(methods, x, strict=True):
        print(name, row.mean((0, 1, 2)).round(5), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--start", type=int, default=300100)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--charge", action="store_true")
    p.add_argument("--methods", nargs="+", default=None)
    args = p.parse_args()
    methods = args.methods or (BUDGETS[:-2] if args.charge else BUDGETS)
    run(args.path, range(args.start, args.start + args.n), methods, args.jobs, args.out, charge=args.charge)
