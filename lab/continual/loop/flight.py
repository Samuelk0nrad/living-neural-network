"""Extend the native planar flight test to 60 s and measure time at risk at 50 Hz."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from functools import partial
from itertools import product

import numpy as np

from ...worlds.drone import DOWN_TICKS, DT
from .. import motion_check
from . import anchors, archive, cohort, coverage, coverage_eval
from .rhythm import Rhythm

BODY = "raw_drone"
FITS = coverage.FITS
PLAN = coverage_eval.PLAN
REFINEMENT = coverage_eval.REFINEMENT
WINDOWS = (20, 60)
FIELDS = ("reward", "events", "seconds", "risk_ticks", "survived_ticks", "distance_sum")
TICKS = (1000, 3000)


def cases(plan=PLAN):
    return (*plan.learned, "zero", "expert", "hover")


def shapes(plan=PLAN):
    trials = (len(cases(plan)), len(archive.DELAYS), cohort.LIVES)
    return {"values": (*trials, len(WINDOWS), len(FIELDS)), "events": (*trials, TICKS[-1])}


CASES = cases()
SHAPE = shapes()["values"]
EVENT_SHAPE = shapes()["events"]


def path(i, plan=PLAN):
    if i not in FITS:
        raise ValueError("Unregistered flight fit")
    return plan.root / "flight" / f"{i}.npz"


def same_sign(seed):
    """Probe a separate copy of the motor cable. Leave its command history untouched."""
    body = motion_check.body(BODY, int(seed))
    cable = deepcopy(body._wiring)
    positive = np.ones(body.motors)
    commands = {alias: positive[indices] for alias, indices in body._commands.items()}
    physical = cable.to_body(commands, body._actuators)["rotors"]
    if physical.shape != (2,) or not np.all(abs(physical) == 1) or cable.faults:
        raise ValueError("Unexpected planar motor wiring")
    return bool(physical[0] == physical[1])


def metadata(i, plan=PLAN):
    starts = coverage_eval.starts(i, plan)
    return {
        "seed": i,
        "starts": starts,
        "body": BODY,
        "cases": cases(plan),
        "delays": archive.DELAYS,
        "windows": WINDOWS,
        "fields": FIELDS,
        "same_sign": np.array([same_sign(s) for s in starts]),
        "tick_ms": 20,
        "command_ms": 40,
        "recovery_ticks": DOWN_TICKS,
        "sources": tuple(archive.digest(coverage.path(k, i)) for k in plan.learned),
        "native": archive.digest(coverage_eval.path(i, plan)),
    }


class _Flight:
    """Measure the real visit after each tick, outside the agent's observation path."""

    def __init__(self, seed):
        self.body = motion_check.body(BODY, int(seed))
        self.launch = self.body._world.pos.copy()
        self.pending = np.zeros(self.body.motors)
        self.events = np.zeros(TICKS[-1], dtype=bool)
        self.ticks = self.crashes = self.risk = 0
        self.first = TICKS[-1]
        self.distance = 0.0
        self.down = self.body._world.down

    def _after_tick(self):
        world = self.body._world
        event = world.crashes - self.crashes
        if event not in (0, 1) or (event and self.down):
            raise ValueError("Invalid crash or recovery tick")
        self.events[self.ticks] = event
        self.ticks += 1
        # self.down still holds the value from before the tick. The last
        # recovery tick ends at launch, but it never had a chance to crash.
        if not self.down:
            self.risk += 1
            if event:
                self.first = min(self.first, self.ticks)
            else:
                self.distance += np.linalg.norm(world.target - world.pos)
        self.down = world.down
        self.crashes = world.crashes

    def control(self, case):
        if case == "zero":
            return np.zeros(self.body.motors)
        if case == "expert":
            return anchors._expert(self.body)
        if case != "hover":
            raise ValueError("Unknown privileged reference")
        # Ask the existing script a different question on a shallow copy.
        # The real target, random stream and scoring world are never changed.
        proxy = copy(self.body)
        proxy._world = copy(self.body._world)
        proxy._world.target = self.launch
        return anchors._expert(proxy)

    def move(self, issued, delay):
        active = self.pending if delay else issued
        self.pending = issued.copy()
        return self.body.step(active, ticks=2, on_tick=self._after_tick)

    def summary(self):
        return self.crashes, DT * min(self.first, self.ticks), self.risk, self.risk - self.crashes, self.distance


def measure(case, net, seeds, delay, plan=PLAN):
    """One uninterrupted visit per start. Only real packets and rewards enter Rhythm."""
    if (
        case not in cases(plan)
        or (case in plan.learned) != (net is not None)
        or isinstance(delay, bool)
        or not isinstance(delay, (int, np.integer))
        or delay not in archive.DELAYS
    ):
        raise ValueError("Unexpected controller or motor delay")
    seeds = tuple(seeds)
    if (
        not seeds
        or any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected distinct nonnegative integer starts")
    if DT != 0.02 or tuple(dt * DT for dt in TICKS) != WINDOWS:
        raise ValueError("Planar simulator clock changed")
    flights = [_Flight(s) for s in seeds]
    n = len(flights)
    results = np.empty((n, len(WINDOWS), len(FIELDS)))
    frames = np.empty((TICKS[-1] // 4, n))
    if net is not None:
        body = flights[0].body
        driver = Rhythm(net, len(body.observation), body.motors, seeds)
        feedback = np.zeros(n)
        always = np.ones(n, dtype=bool)

    def move(commands):
        return np.array([visit.move(u, delay) for visit, u in zip(flights, commands, strict=True)])

    def readings():
        return np.stack([visit.body.observation for visit in flights])

    for t in range(len(frames)):
        if net is None:
            early = move([v.control(case) for v in flights])
            late = move([v.control(case) for v in flights])
            frames[t] = 0.5 * (early + late)
        else:
            early = move(driver.start(readings(), feedback, requests=always))
            late = move(driver.middle(readings(), early))
            frames[t], feedback = driver.complete(late)
        ticks = 4 * (t + 1)
        if ticks in TICKS:
            if any(v.ticks != ticks for v in flights):
                raise ValueError("A flight missed a physics tick")
            j = TICKS.index(ticks)
            results[:, j, 0] = np.repeat(frames[: t + 1], 4, axis=0).mean(axis=0)
            results[:, j, 1:] = [v.summary() for v in flights]
    return results, np.stack([v.events for v in flights])


def _job(job, *, plan=PLAN):
    case, i, delay = job
    net = coverage.model(case, i) if case in plan.learned else None
    return measure(case, net, coverage_eval.starts(i, plan), delay, plan)


def _check_ticks(values, events):
    """Reconstruct tick exposure independently from just the archived crash times."""
    counts = np.zeros((*events.shape[:-1], events.shape[-1] + 1), dtype=np.int16)
    np.cumsum(events, axis=-1, out=counts[..., 1:])
    # A tick starts on the ground iff one of the previous 50 ticks was a crash.
    before = np.maximum(0, np.arange(events.shape[-1]) - DOWN_TICKS)
    grounded = counts[..., :-1] != counts[..., before]
    if (events & grounded).any():
        raise ValueError("Crash during forced recovery")
    for j, stop in enumerate(TICKS):
        hits = counts[..., stop]
        first = np.where(hits > 0, events[..., :stop].argmax(axis=-1) + 1, stop)
        risk = stop - grounded[..., :stop].sum(axis=-1)
        expected = np.stack((hits, first * DT, risk, risk - hits), axis=-1)
        if not np.array_equal(values[..., j, 1:5], expected):
            raise ValueError("Flight exposure or first event differs from crash ticks")
    rewards, distances = values[..., 0], values[..., -1]
    # The second window includes the first. Check each segment separately.
    reward_sum = np.diff(rewards * np.array(TICKS), prepend=0, axis=-1)
    distance_sum = np.diff(distances, prepend=0, axis=-1)
    survived = np.diff(values[..., 4], prepend=0, axis=-1)
    length = np.diff(TICKS, prepend=0)
    # A crash or a forced recovery always gives -1, even on the launch tick.
    if (
        (reward_sum < -length - 1e-8).any()
        or (reward_sum > 2 * survived - length + 1e-8).any()
        or (distance_sum < 0).any()
        or (distance_sum[survived == 0] != 0).any()
    ):
        raise ValueError("Impossible flight reward or distance")


def _check_native(values, native, plan=PLAN):
    for k in (*plan.learned, "zero", "expert"):
        observed = values[cases(plan).index(k), :, :, 0]
        if k in plan.learned:
            row = native["values"][plan.cases.index(k), archive.BODIES.index(BODY)]
            expected = row[..., [0, 3]]
        else:
            row = native[k][coverage_eval.ANCHORS[k].index(BODY)]
            expected = row[..., :2]
            first = (np.rint(observed[..., 2] / DT) + 1) // 2
            if not np.array_equal(first * 0.04, row[..., 2]):
                raise ValueError("Different first event from the native reference")
        if not np.allclose(observed[..., :2], expected, atol=1e-12, rtol=0):
            raise ValueError(f"Different 20 s flight from the native panel for {k}")


def check(i, data, plan=PLAN):
    meta = metadata(i, plan)
    if set(data) != meta.keys() | {"values", "events"} or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in meta.items()
    ):
        raise ValueError("Different flight sources, starts, axes or cable signs")
    values, events = data["values"], data["events"]
    dims = shapes(plan)
    if (
        values.shape != dims["values"]
        or values.dtype != np.float64
        or not np.isfinite(values).all()
        or events.shape != dims["events"]
        or events.dtype != np.bool_
    ):
        raise ValueError("Incomplete or nonfinite flights")
    _check_ticks(values, events)
    for a in (values, events):
        zero = a[cases(plan).index("zero")]
        if not np.array_equal(zero[0], zero[1]):
            raise ValueError("Delaying zero commands changed the flight")
    _check_native(values, coverage_eval.read(i, plan), plan)


def read(i, plan=PLAN):
    with np.load(path(i, plan), allow_pickle=False) as raw:
        data = dict(raw)
    check(i, data, plan)
    return data


def collect(pool, i, *, resume, replay, plan=PLAN):
    dest = path(i, plan)
    if replay and resume:
        raise ValueError("Replay must recompute every flight")
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(i, plan)
        return
    original = read(i, plan) if replay else None
    data = metadata(i, plan)
    dims = shapes(plan)
    jobs = product(cases(plan), [i], archive.DELAYS)
    rows, events = zip(*pool.map(partial(_job, plan=plan), jobs), strict=True)
    data["values"] = np.stack(rows).reshape(dims["values"])
    data["events"] = np.stack(events).reshape(dims["events"])
    check(i, data, plan)
    if replay:
        for key in ("values", "events"):
            np.testing.assert_array_equal(original[key], data[key], err_msg="Different flight replay for " + key)
    else:
        archive.output(dest, **data)
    print("Replayed" if replay else "Measured", "flight", i, flush=True)


def validate(plan=PLAN):
    files = {path(i, plan) for i in FITS}
    if files != set((plan.root / "flight").rglob("*.npz")):
        raise ValueError("Incomplete flight inventory")
    for i in FITS:
        for case in plan.learned:
            coverage.model(case, i)
        read(i, plan)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for key in ("evaluate", "replay"):
        mode.add_argument("--" + key, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refinement", action="store_true", help="Use the separately registered refinement panel")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    plan = REFINEMENT if args.refinement else PLAN
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, resume=args.resume, replay=args.replay, plan=plan)


if __name__ == "__main__":
    main()
