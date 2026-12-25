"""Paired interventions on predictive recurrence, resource requests and packet delivery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check
from ..proposals.spec import MAIN
from .archive import digest, output
from .compute import move
from .confidence import CHECKS
from .config import CONDITIONED, FUTURES, GROUNDED, RETURN_SPANS
from .imagine import Futures
from .policy import load

METHODS = (
    "learned",
    "shuffled",
    "rotated",
    "flat",
    "no-motion",
    "no-reward",
    "rotate",
    "extra-0",
    "extra-1",
    "extra-2",
    "extra-4",
)
INTERRUPT = ("before-only", "after-only", "before-all", "after-all")
SENSITIVITY = ("exploration", "concentrated", "distributed", "extra-3")
FIELDS = ("mean", "early", "late", "crashes", "power", "extra", "revision", "spread")
EVIDENCE = ("estimate", "actual", "motion_miss", "motion_size", "attention", "chance_to_continue", "spread", "previous")


def audit(agent, worlds, delay, pending, depth):
    """Compare successive open-loop predictions with independent physical copies.

    Every path advances each time here to avoid selecting only the paths
    that request more computation. This test never changes the acting agent.
    """
    branch = deepcopy(agent)
    b, k = branch.active.shape
    copies = [deepcopy(worlds) for _ in range(k)]
    x = branch.positions.copy()
    initial = branch.feedback.copy()
    queue = np.broadcast_to(pending[:, None], (b, k, pending.shape[1]))
    rows = []
    for j in range(depth):
        commands = branch.branch_commands()
        next_x, score = branch.predict()
        applied = queue if delay else commands
        actual = np.stack([move(w, u, 2) for w, u in zip(copies, applied.transpose(1, 0, 2), strict=True)], 1)
        measured = np.array([[w.observation for w in path] for path in copies]).transpose(1, 0, 2)
        spread = np.abs(commands[:, :, None] - commands[:, None, :]).mean(-1).sum(-1) / max(1, k - 1)
        rows.append(
            np.stack(
                (
                    score,
                    actual,
                    abs(measured - next_x).mean(-1),
                    abs(measured - x).mean(-1),
                    branch.influence().mean(-1),
                    branch.probabilities(),
                    spread,
                    initial,
                ),
                -1,
            )
        )
        queue = commands
        if j + 1 < depth:
            branch.project(np.ones_like(branch.active))
    return np.stack(rows, 1)


def predict_window(agent, worlds, delay, pending, depth, plan, intervention):
    """Spend one available window. Only the exact-outcome diagnostic gets simulator copies."""
    spent = agent.spent.copy()
    if intervention == "exact":
        if agent.conditioned:
            raise ValueError("Direct readout replacement cannot override a conditioned forecast")
        if plan is None:
            raise ValueError("Exact outcomes require a previously measured fixed budget")
        # A state's successor is computed on demand only for active paths.
        copies = {}
        queue = np.repeat(pending[:, None], agent.paths, axis=1)
    for j in range(depth - 1):
        mask = None if plan is None else plan > j
        if intervention == "exact":
            # Overwrite only the two forecast coordinates, on the evaluator's
            # copy of the output. This diagnostic can never be a live policy.
            proposed = agent.branch_commands()
            y = agent.out.reshape(*agent.active.shape, agent.sensors, agent.u.shape[1], -1)
            for row, k in zip(*np.nonzero(mask), strict=True):
                if j == 0:
                    copies[row, k] = deepcopy(worlds[row])
                w = copies[row, k]
                u = proposed[row, k]
                actual = w.step(queue[row, k] if delay else u, ticks=2)
                queue[row, k] = u
                y[row, k, :, :, 1] = (5 * (w.observation - agent.positions[row, k]))[:, None]
                y[row, k, :, :, 2] = 5 * (actual - agent.feedback[row, k])
        agent.project(mask, intervention="none" if intervention == "exact" else intervention)
        if not agent.active.any():
            break
    return agent.spent - spent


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
    price=0.25,
    intervention="none",
    evidence=True,
    measure=False,
    prefix=False,
    continuous=False,
    explore=False,
    conditioned=False,
):
    if delay not in (0, 40):
        raise ValueError("Invalid motor lag")
    windows = 2 if continuous and evidence else 1
    if schedule is not None and (
        schedule.shape != (windows * length, len(seeds), paths)
        or schedule.dtype.kind not in "iu"
        or (schedule < 0).any()
        or (schedule > depth - 1).any()
    ):
        raise ValueError("Invalid allocation")
    worlds = [motion_check.body(body, s) for s in seeds]
    agent = Futures(
        net,
        len(worlds[0].observation),
        worlds[0].motors,
        seeds,
        paths,
        prefix=prefix,
        explore=explore,
        conditioned=conditioned,
    )
    pending = np.zeros_like(agent.u)
    feedback = np.zeros(len(seeds))
    records, calls, effort, change, spread, details = [], [], [], [], [], []
    for t in range(length):
        x = np.stack([w.observation for w in worlds])
        agent.receive(x, feedback, elapsed=0.5 if t and evidence else 1.0, price=price)
        first = agent.issue()
        if measure and t in CHECKS:
            details.append(audit(agent, worlds, delay, pending, depth))
        proposed = agent.candidates()
        spread.append(np.abs(proposed - first[:, None]).mean((1, 2)))
        # The command is already fixed. None of the physical effects of that
        # command enter these updates, except in the explicit oracle test.
        plan = None if schedule is None else schedule[t * windows]
        calls.append(predict_window(agent, worlds, delay, pending, depth, plan, intervention))
        early = move(worlds, pending if delay else first, 2)
        if evidence:
            agent.update(np.stack([w.observation for w in worlds]), early, slice(None), elapsed=0.5)
        second = agent.issue()
        if windows == 2:
            if measure and t in CHECKS:
                details.append(audit(agent, worlds, delay, first, depth))
            plan = None if schedule is None else schedule[t * windows + 1]
            calls.append(predict_window(agent, worlds, delay, first, depth, plan, intervention))
        late = move(worlds, first if delay else second, 2)
        pending = second
        change.append(abs(first - second).mean(1))
        effort.append((0.5 * (first**2 + second**2)).mean(1))
        records.append(0.5 * (early + late))
        feedback = late if evidence else records[-1]
    calls = np.stack(calls)
    if schedule is not None and not np.array_equal(calls, schedule):
        raise ValueError("Path count differs from assigned budget")
    r = np.repeat(records, 4, 0)
    values = np.stack(
        (
            r.mean(0),
            r[:length].mean(0),
            r[2 * length :].mean(0),
            [w.crashes for w in worlds],
            np.mean(effort, 0, dtype=np.float64),
            calls.sum((0, 2)) / length,
            np.mean(change, 0, dtype=np.float64),
            np.mean(spread, 0, dtype=np.float64),
        ),
        -1,
    )
    return values, calls, np.array(details)


def reallocate(calls, seeds, concentrate, *, limit=3):
    """Spend identical path updates, either in deep bursts or across windows.

    The assignments are independent of sensory input and score. Depth
    counts path transitions, which do not have equal wall-clock cost.
    """
    t, b, k = calls.shape
    if b != len(seeds) or not np.issubdtype(calls.dtype, np.integer) or (calls < 0).any() or (calls > limit).any():
        raise ValueError("Invalid budget")
    result = np.zeros_like(calls)
    for row, seed in enumerate(seeds):
        rng = np.random.default_rng([seed, 120873])
        windows = rng.permutation(t)
        total = int(calls[:, row].sum())
        if concentrate:
            order = (windows[:, None] * k + rng.permuted(np.broadcast_to(np.arange(k), (t, k)), axis=1)).ravel()
            grants = np.clip(total - limit * np.arange(t * k), 0, limit)
        else:
            order = rng.permutation(t * k)
            grants = (total + t * k - 1 - np.arange(t * k)) // (t * k)
        result[order // k, row, order % k] = grants
    return result


def trial(job):
    path, body, seeds, delay, methods, evidence, length = job
    net, meta = load(path)
    cfg = meta["recipe"]
    if cfg["clock"] not in FUTURES:
        raise ValueError("Needs a predictive trajectory checkpoint")
    k, d = cfg["fork"], cfg["depth"]
    args = net, body, seeds, delay, k
    options = {
        "evidence": evidence,
        "length": length,
        "prefix": cfg["clock"] in GROUNDED,
        "continuous": cfg["clock"] == "continuous",
        "conditioned": cfg["clock"] in CONDITIONED,
    }
    if "exact" in methods and RETURN_SPANS.get(cfg["clock"], 1) > 1:
        raise ValueError("One-step outcomes cannot replace a multi-step forecast")
    base, calls, details = visit(*args, d, measure=True, **options)
    rows = []
    for method in methods:
        if method == "learned":
            rows.append(base)
            continue
        if method == "exploration":
            rows.append(visit(*args, d, explore=True, **options)[0])
            continue
        if method in ("concentrated", "distributed"):
            plan = reallocate(calls, seeds, method == "concentrated")
        elif method in INTERRUPT:
            if not (options["continuous"] and evidence):
                raise ValueError("This timing intervention requires two real packets")
            plan = calls.copy()
            keep = 0 if method.startswith("before") else 1
            if method.endswith("-all"):
                plan[keep::2] += calls[1 - keep :: 2]
            plan[1 - keep :: 2] = 0
        elif method == "rotated":
            plan = np.roll(calls, 1, axis=-1)
        elif method == "shuffled":
            plan = np.stack(
                [np.random.default_rng([s, 120819]).permutation(calls[:, i]) for i, s in enumerate(seeds)], 1
            )
        elif method.startswith("extra-"):
            plan = np.full_like(calls, int(method[6:]))
        else:
            plan = calls
        if not (method.startswith("extra-") or method.endswith("-only")) and not np.array_equal(
            plan.sum((0, 2)), calls.sum((0, 2))
        ):
            raise ValueError("Unmatched path budgets")
        mode = method if method in ("flat", "no-motion", "no-reward", "rotate", "exact", "swap-command") else "none"
        rows.append(visit(*args, max(d, int(plan.max() + 1)), schedule=plan, intervention=mode, **options)[0])
    return np.stack(rows), calls, details


def run(path, seeds, methods, jobs, out, *, evidence=True, length=250, bodies=MAIN):
    delays = (0, 40)
    # Split the expensive flight simulation by life. Every life has its own
    # noise, request draws and schedule, also when the batch size changes.
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or jobs < 1 or length < 1:
        raise ValueError("Provide unique starts and positive workers and duration")
    keys = list(product(bodies, delays))
    tasks = []
    for b, d in sorted(keys, key=lambda x: x[0] != "quad"):
        size = 4 if b == "quad" else len(seeds)
        tasks.extend((path, b, seeds[i : i + size], d, methods, evidence, length) for i in range(0, len(seeds), size))
    groups = {key: [] for key in keys}
    with ProcessPoolExecutor(jobs) as pool:
        for task, result in zip(tasks, pool.map(trial, tasks), strict=True):
            groups[task[1], task[3]].append(result)

    def joined(group):
        return tuple(np.concatenate(a, axis=1) for a in zip(*group, strict=True))

    x, budget, probes = map(np.stack, zip(*(joined(group) for group in groups.values()), strict=True))

    def reshape(x):
        return x.reshape(len(bodies), len(delays), *x.shape[1:])

    x = np.moveaxis(reshape(x), 2, 0)
    if out:
        output(
            out,
            values=x,
            bodies=bodies,
            methods=methods,
            fields=FIELDS,
            seeds=list(seeds),
            checks=[at for at in CHECKS if at < length],
            windows=budget.shape[1] // length,
            source=digest(path),
            delays=delays,
            budget=reshape(budget),
            probes=reshape(probes),
            probe=EVIDENCE,
            fresh=evidence,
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
    p.add_argument("--no-packet", action="store_true")
    p.add_argument(
        "--methods", nargs="+", default=METHODS, choices=(*METHODS, "exact", "swap-command", *INTERRUPT, *SENSITIVITY)
    )
    args = p.parse_args()
    run(
        args.path,
        range(args.start, args.start + args.n),
        args.methods,
        args.jobs,
        args.out,
        evidence=not args.no_packet,
    )
