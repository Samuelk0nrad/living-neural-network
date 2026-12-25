"""One CPU thread, with a separate budget for each sensor packet.

The simulator advances synchronously. PathStream computes private projections
inside middle() and complete(), before consuming the corresponding reading.
Charge these to the interval after the command already sent, and charge each
real correction separately. These are elapsed-time samples, not evidence of
asynchronous execution, preemption or a hard real-time guarantee.
"""

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .. import command_interval, motion_check, proposal_sampling
from ..attention import latency, model_latency
from ..proposals import spec
from ..trust.timing import LAYOUTS
from . import (
    archive,
    cohort,
    drive,
    exercises,
    future_check,
    live_files,
    reference,
    streaming,
)
from .imagine import PathStream
from .policy import Stream
from .rhythm import Rhythm

LIVE = ("single", "stream", "full", "joint", "budget", "long-mixed", "long-changing")
PILOTS = {"future": "z3072", "anchored": "ad3072", "ongoing": "ag3072", "no-extra": "ag3072"}
TWO_WINDOWS = ("ongoing", "no-extra")
CASES = ("rank", *LIVE, *PILOTS)
PHASES = ("first", "internal", "middle", "observe", "first_physics", "following", "second_physics")
SEEDS = tuple(range(445000, 445003))
LENGTH = 250
ORDER = 12080
SAMPLES = cohort.DATA / "latency.json.gz"


class TimedPaths(PathStream):
    """Measure projection work within the actual driver, including declined requests."""

    def _project(self):
        begin = perf_counter_ns()
        super()._project()
        self.projection_ns = perf_counter_ns() - begin if self.extra else 0


def schedule():
    rng = np.random.default_rng(ORDER)
    for seed in SEEDS:
        for body in rng.permutation(list(LAYOUTS)).tolist():
            for case in rng.permutation(CASES).tolist():
                yield case, body, seed


def identity(case, root):
    if case == "rank":
        return spec.rank(1020)[1]
    if case in LIVE:
        return live_files.SPECS["r12-" + case]["sha256"]
    return archive.digest(exercises.checkpoint(PILOTS[case], root))


def time_visit(case, body, seed, root, *, length=LENGTH):
    """Exclude loading and connection. Include state changes and motor proposal draws."""
    world = motion_check.body(body, seed)
    inputs, motors = len(world.observation), world.motors
    if (inputs, motors) != LAYOUTS[body]:
        raise ValueError("Unexpected layout")
    forecasts = case in PILOTS
    continuous = case in TWO_WINDOWS
    direct = case == "single"
    if case == "rank":
        model = spec.rank(1020)[0].make_agent(seed)
        model.connect(inputs + 1, motors)
        menus = command_interval.proposals(seed, motors, 4, "budget")
        previous = np.append(world.observation, 0.0)
    elif forecasts:
        net, meta = exercises.model(PILOTS[case], root)
        cfg = meta["recipe"]
        if (cfg["clock"], cfg["fork"], cfg["depth"]) != ("continuous" if continuous else case, 3, 3):
            raise ValueError("Wrong predictive checkpoint")
        model = TimedPaths(
            net, inputs, motors, [seed], paths=cfg["fork"], extra=0 if case == "no-extra" else 2, continuous=continuous
        )
        # Z and AD predate the first-command constraint. Both use a
        # single projection window and each path's individual command.
        model.agent.prefix = continuous
        paths = np.empty((length, 2, cfg["fork"]), np.int32)
    else:
        key = "r12-" + case
        net = live_files.load(key, cohort.FOLDER)
        model = (Stream if direct else Rhythm)(net, inputs, motors, [seed])
        full = live_files.SPECS[key]["full"]
    samples = np.zeros((length, len(PHASES)), np.int64)
    score = np.empty(length)
    counts = np.ones(length, np.int32)
    feedback = np.zeros(1)
    wall = perf_counter_ns()
    for i, ns in enumerate(samples):
        t = perf_counter_ns()
        if case == "rank":
            offered = proposal_sampling.transform(next(menus), "radius-square")
            choice = model.choose(previous, offered, horizon=2)
            a = perf_counter_ns()
            score[i] = world.step(choice, ticks=4)
            b = perf_counter_ns()
            after = np.append(world.observation, score[i])
            model.observe(choice, after - previous, before=previous)
            previous = after
            ns[:] = a - t, 0, 0, perf_counter_ns() - b, b - a, 0, 0
            continue
        x = world.observation[None]
        if direct:
            first = model.step(x, feedback)
            a = perf_counter_ns()
            score[i] = world.step(first[0], ticks=4)
            b = perf_counter_ns()
            feedback[0] = score[i]
            ns[:] = a - t, 0, 0, perf_counter_ns() - b, b - a, 0, 0
            continue
        if forecasts:
            first = model.start(x, feedback)
        else:
            first = model.start(x, feedback, requests=[True] if full else None)
        a = perf_counter_ns()
        early = world.step(first[0], ticks=2)
        c = perf_counter_ns()
        second = model.middle(world.observation[None], [early])
        before = model.projection_ns if forecasts else 0
        d = perf_counter_ns()
        late = world.step(second[0], ticks=2)
        e = perf_counter_ns()
        mean, feedback = model.complete(np.array([late]))
        f = perf_counter_ns()
        after = model.projection_ns if continuous else 0
        ns[:] = a - t, before, d - c - before, f - e - after, c - a, after, e - d
        score[i] = mean[0]
        counts[i] = model.agent.calls[0]
        if forecasts:
            paths[i, 0], paths[i, 1] = model.before[0], model.after[0]
    row = {
        "case": case,
        "body": body,
        "seed": seed,
        "wall_ns": perf_counter_ns() - wall,
        "samples_ns": samples.tolist(),
        "calls": counts.tolist(),
        "mean": float(score.mean()),
        "crashes": int(world.crashes),
    }
    if forecasts:
        row["paths"] = paths.tolist()
    return row


def replay(row, root):
    """Recreate rewards and the exact schedule outside the measurement loop."""
    case, body, seed = row["case"], row["body"], row["seed"]
    n = len(row["calls"])
    calls = np.ones(n, dtype=int)
    if case == "rank":
        if n != 250:
            raise ValueError("Rank requires one full visit")
        values = reference.control("rank", 1020, body, 0, seed)
    elif case in PILOTS:
        net, _ = exercises.model(PILOTS[case], root)
        paired = case in TWO_WINDOWS
        plan = np.zeros((2 * n, 1, 3), dtype=int) if case == "no-extra" else None
        outcomes, budget, _ = future_check.visit(
            net, body, [seed], 0, 3, 3, length=n, schedule=plan, prefix=paired, continuous=paired
        )
        values = outcomes[0]
        paths = np.zeros((n, 2, 3), dtype=int)
        paths[:, : 2 if paired else 1] = budget[:, 0].reshape(n, -1, 3)
        calls = 2 + paths.max(axis=2).sum(axis=1)
        if not np.array_equal(paths, row["paths"]) or not np.isclose(paths.sum() / n, values[5], rtol=0, atol=1e-12):
            raise ValueError("Timed path budget differs from independent replay")
    else:
        key = "r12-" + case
        net = live_files.load(key, cohort.FOLDER)
        if case == "single":
            values = drive.group(net, body, [seed], 0, length=n)[0]
        else:
            plan = np.full((n, 1), 2) if live_files.SPECS[key]["full"] else None
            outcomes, budget = streaming.rollout(net, body, [seed], 0, schedule=plan, length=n)
            values, calls = outcomes[0], budget[:, 0]
    if (
        not np.isclose(values[0], row["mean"], atol=1e-12, rtol=0.0)
        or values[3] != row["crashes"]
        or not np.array_equal(calls, row["calls"])
    ):
        raise ValueError("Timed trajectory differs from independent replay")


def fingerprint(data):
    """Cover both the raw elapsed times and their associated controller outcomes."""
    payload = {k: v for k, v in data.items() if k != "sha256"}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def collect(root):
    data = dict(
        **model_latency.machine(),
        start=datetime.now(UTC).isoformat(),
        order=ORDER,
        phases=list(PHASES),
        threads=dict.fromkeys(latency.THREADS, "1"),
        weights={c: identity(c, root) for c in CASES},
        runs=[],
    )
    for case, body, seed in schedule():
        record = time_visit(case, body, seed, root, length=LENGTH)
        data["runs"].append({**record, "load": os.getloadavg()[0]})
        if len(data["runs"]) % len(CASES) == 0:
            print("Timing", body, seed, flush=True)
    data["end"] = datetime.now(UTC).isoformat()
    data["sha256"] = fingerprint(data)
    validate(data, root)
    print("Checking scores, failures and update schedules against independent visits", flush=True)
    for row in data["runs"]:
        replay(row, root)
    return data


def validate(data, root):
    if (
        len(data["affinity"]) != 1
        or type(data["affinity"][0]) is not int
        or data["affinity"][0] < 0
        or data["threads"] != dict.fromkeys(latency.THREADS, "1")
        or data["order"] != ORDER
        or data["phases"] != list(PHASES)
        or data["weights"] != {c: identity(c, root) for c in CASES}
    ):
        raise ValueError("Unexpected CPU pinning, order, phases or weights")
    span = (datetime.fromisoformat(data["end"]) - datetime.fromisoformat(data["start"])).total_seconds()
    if sum(r["wall_ns"] for r in data["runs"]) > span * 1e9:
        raise ValueError("Times cannot span the recorded duration")
    for (case, body, seed), row in zip(schedule(), data["runs"], strict=True):
        ns = np.asarray(row["samples_ns"])
        calls = np.asarray(row["calls"])
        if (
            (row["case"], row["body"], row["seed"]) != (case, body, seed)
            or not 0 <= row["load"] < np.inf
            or not -1.00001 <= row["mean"] <= 1.00001
            or type(row["wall_ns"]) is not int
            or row["wall_ns"] <= 0
            or type(row["crashes"]) is not int
            or not 0 <= row["crashes"] <= 4 * LENGTH
            or ns.shape != (LENGTH, len(PHASES))
            or ns.dtype.kind != "i"
            or np.any(ns < 0)
            or (ns > row["wall_ns"]).any()
            or ns.sum() > row["wall_ns"]
            or calls.shape != (LENGTH,)
            or calls.dtype.kind != "i"
            or not np.all(ns[:, [0, 3, 4]] > 0)
        ):
            raise ValueError("Invalid measured time or visit")
        split = case not in ("rank", "single")
        if (
            np.any((ns[:, [2, 6]] > 0) != split)
            or np.any((ns[:, 5] > 0) != (case == "ongoing"))
            or np.any((ns[:, 1] > 0) != (case in PILOTS and case != "no-extra"))
        ):
            raise ValueError("Inconsistent packet or projection timing")
        if case in PILOTS:
            paths = np.asarray(row.get("paths"))
            if (
                paths.shape != (LENGTH, 2, 3)
                or paths.dtype.kind != "i"
                or np.any((paths < 0) | (paths > 2))
                or (case != "ongoing" and np.any(paths[:, 1]))
                or (case == "no-extra" and np.any(paths))
                or not np.array_equal(calls, 2 + paths.max(2).sum(1))
            ):
                raise ValueError("Invalid path budget or neural call count")
        else:
            low, high = (1, 1) if not split else (2, 2) if live_files.SPECS["r12-" + case]["full"] else (1, 2)
            if "paths" in row or np.any((calls < low) | (calls > high)):
                raise ValueError("Inconsistent neural call count")
    if data.get("sha256") != fingerprint(data):
        raise ValueError("Changed timing archive")
    return data


def stats(values, limit):
    x = values.ravel() / 1e6
    return {
        "n": len(x),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "worst": float(x.max()),
        "deadline": limit,
        "misses": int((x > limit).sum()),
    }


def summary(data, case, body=None):
    """Sum samples before computing percentiles.

    The packet budget counts the work attributable to each sent command.
    In the sequential simulator the private work actually runs at the next
    reading. Also report how long that reading waits until a command is
    available. Terminal bookkeeping has no next command in the same visit.
    """
    rows = [r for r in data["runs"] if r["case"] == case and (body is None or r["body"] == body)]
    ns = np.stack([r["samples_ns"] for r in rows])
    ms = 80 if case in ("rank", "single") else 40
    first, internal, middle, observe, early, following, late = np.moveaxis(ns, -1, 0)
    before = first + internal
    after = middle + following + observe
    total = before + after
    ready = first.copy()
    ready[:, 1:] += (following + observe)[:, :-1]
    result = {
        "first": stats(first, ms),
        "total": stats(total, 80),
        "complete": stats(ns.sum(-1), 80),
        "cold": stats(ns[:, 0, 0], ms),
    }
    if ms == 40:
        result.update(
            middle=stats(middle, 40),
            before_packet=stats(before, 40),
            after_packet=stats(after, 40),
            packets=stats(np.stack((before, after), -1), 40),
            complete_packets=stats(np.stack((before + early, after + late), -1), 40),
            synchronous_packets=stats(np.stack((ready, internal + middle), -1), 40),
        )
    else:
        result.update(
            packets=result["total"], complete_packets=result["complete"], synchronous_packets=stats(ready, 80)
        )
    if case in PILOTS:
        result.update(projection_before=stats(internal, 40), projection_after=stats(following, 40))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", action="store_true")
    p.add_argument(
        "--replay", action="store_true", help="Recheck saved outcomes and budgets without measuring time again"
    )
    p.add_argument("--root", type=Path, default=cohort.FOLDER / "development")
    p.add_argument("--out", type=Path, default=SAMPLES)
    args = p.parse_args()
    if args.collect:
        model_latency.write(args.out, collect(args.root))
    data = validate(model_latency.read(args.out), args.root)
    if args.replay and not args.collect:
        for row in data["runs"]:
            replay(row, args.root)
    for k in CASES:
        result = summary(data, k)
        print(k, "controller per cycle", result["total"], "per packet", result["packets"])
