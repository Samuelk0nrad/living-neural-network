"""More matched starts for Tracker motor changes and truthful hidden goal reversals only."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import batched, chain, product

import numpy as np

from .. import motor_switch, ring, timed_goals
from . import (
    archive,
    cohort,
    coverage,
    coverage_eval,
    guard_groups,
    guards,
    preference,
    wiring_reset,
)

PLAN = coverage_eval.CHANGING
ROOT = coverage.CHANGING / "adaptation"
FITS = coverage.FITS
CASES = PLAN.learned
MODES = ("switched", "steady", "motor_0", "motor_1")
FAMILIES = ring.FAMILIES
WINDOWS = preference.WINDOWS
TRACKER_WINDOWS = WINDOWS[1:]
TRACES = ("before_switch", "complete", "noise")
FIRST = 1460000
EXTRA = 24
N_STARTS = cohort.LIVES + EXTRA
ARRAYS = ("tracker", "goals", "tracker_digests", "goal_digests")


def starts(i):
    first = FIRST + FITS.index(i) * EXTRA
    seeds = (*coverage_eval.starts(i, PLAN), *range(first, first + EXTRA))
    if len(seeds) != N_STARTS or len(set(seeds)) != N_STARTS:
        raise ValueError("Unexpected or duplicate adaptation starts")
    return seeds


def path(i):
    if i not in FITS:
        raise ValueError("Unregistered changing-practice fit")
    return ROOT / f"{i}.npz"


def metadata(i):
    if (
        PLAN.cases != ("rank", *CASES)
        or "rank" in CASES
        or guards.SWITCH != ("early", "late", "steady_early", "steady_late")
        or wiring_reset.BOUNDS[:2] != ((125, 150), (125, 250))
        or timed_goals.CUT != 500
        or preference.FEEDBACK[0] != "true"
    ):
        raise ValueError("Native adaptation design changed")
    return {
        "seed": i,
        "starts": starts(i),
        "native_count": cohort.LIVES,
        "cases": CASES,
        "sources": [archive.digest(PLAN.checkpoint(case, i)) for case in CASES],
        "body": "tracker",
        "modes": MODES,
        "tracker_windows": TRACKER_WINDOWS,
        "tracker_traces": TRACES,
        "switch_cycle": wiring_reset.CUT,
        "families": FAMILIES,
        "feedback": preference.FEEDBACK[0],
        "windows": WINDOWS,
        "goal_tick": timed_goals.CUT,
        "tick_ms": 20,
        "command_ms": 40,
        "delay_ms": 0,
    }


class _OneMotor:
    """Installed only after 10 s, at the simulator end of the anonymous motor cable."""

    def __init__(self, body, index):
        if body.motors != 2 or index not in (0, 1):
            raise ValueError("Expected one of two external Tracker motors")
        self.body = body
        self.index = index

    @property
    def observation(self):
        return self.body.observation

    def step(self, action, *, ticks, on_tick):
        command = action.copy()
        command[self.index] *= -1
        return self.body.step(command, ticks=ticks, on_tick=on_tick)


def _check_tracker(digests):
    for name in ("before_switch", "noise"):
        d = digests[..., TRACES.index(name), :]
        if not np.all(d == d[..., :1, :]):
            raise ValueError(f"Unmatched Tracker {name} across wiring modes")


def tracker(net, seed, *, independent=False):
    """Reuse the guard's full-rate simulator and its verified fork. All recurrent states stay intact."""

    def prefix():
        return wiring_reset._Visit(net, "tracker", seed).run(wiring_reset.CUT, False)

    common = None if independent else prefix()
    scores, traces = [], []
    for mode in MODES:
        visit = prefix() if independent else common.fork()
        if mode in ("motor_0", "motor_1"):
            visit.body = _OneMotor(visit.body, 0 if mode == "motor_0" else 1)
        values, fingerprints = visit.run(wiring_reset.END, mode == "switched").result()
        scores.append(values[:2])
        traces.append(fingerprints[[wiring_reset.TRACES.index(k) for k in TRACES]])
    digests = np.stack(traces)
    _check_tracker(digests)
    return np.stack(scores), digests


def goals(net, seed):
    """Independent replay from a fresh controller and simulator for each family."""
    histories = []
    for family in FAMILIES:
        body = timed_goals._Reversal(family, seed)
        guards.generated(net, "full", seed, body)
        histories.append(body.body.scores)
    return _goal_scores(histories)


def _goal_scores(histories):
    """Keep the original family order, reductions and digest of every physical tick for one start."""
    scores = np.asarray(histories)
    if scores.shape != (len(FAMILIES), 2 * timed_goals.CUT) or not np.isfinite(scores).all():
        raise ValueError("Incomplete hidden goal history")
    digests = np.stack([np.frombuffer(hashlib.sha256(row).digest(), np.uint8) for row in scores])
    return preference.windows(scores), digests


def _grouped_goals(net, seeds):
    """Run one family at a time through the native guards' eight independent lives."""
    if len(seeds) != cohort.LIVES or len(set(seeds)) != len(seeds):
        raise ValueError("Expected one complete group of distinct adaptation starts")
    histories = []
    for family in FAMILIES:
        worlds = [timed_goals._Reversal(family, seed) for seed in seeds]
        guard_groups._generated(net, seeds, worlds)
        histories.append([world.body.scores for world in worlds])
    return [_goal_scores(rows) for rows in zip(*histories, strict=True)]


def _batch(job):
    case, i, seeds = job
    net = PLAN.model(case, i)
    results = []
    for seed, (g, gd) in zip(seeds, _grouped_goals(net, seeds), strict=True):
        t, td = tracker(net, seed)
        results.append((t, g, td, gd))
    return results


def _replay(job):
    case, i, seed = job
    net = PLAN.model(case, i)
    t, td = tracker(net, seed, independent=True)
    g, gd = goals(net, seed)
    return t, g, td, gd


def shapes():
    base = (len(CASES), N_STARTS)
    return {
        "tracker": (*base, len(MODES), len(TRACKER_WINDOWS)),
        "goals": (*base, len(FAMILIES), len(WINDOWS)),
        "tracker_digests": (*base, len(MODES), len(TRACES), 32),
        "goal_digests": (*base, len(FAMILIES), 32),
    }


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _compare_native(i, data):
    panel = coverage_eval.read(i, PLAN)
    tracker_rows = data["tracker"][:, : cohort.LIVES, :2].reshape(len(CASES), cohort.LIVES, 4)
    if not _same(tracker_rows, panel["switch"][1:, :, motor_switch.BODIES.index("tracker")]):
        raise ValueError("Tracker scores differ from the original changed and steady wiring guards")
    if not _same(data["goals"][:, : cohort.LIVES], panel["reversal"][1:, :, :, 0, :]):
        raise ValueError("Truthful goal scores differ from the original hidden reversals")


def check(i, data, *, require_native=False):
    expected = metadata(i)
    if set(data) != {*expected, *ARRAYS} or any(
        not _same(np.asarray(data[k]), np.asarray(v)) for k, v in expected.items()
    ):
        raise ValueError("Unexpected adaptation starts, controller, clocks or fields")
    for k, shape in shapes().items():
        x = data[k]
        if x.shape != shape:
            raise ValueError(f"Unexpected adaptation shape for {k}")
        if k.endswith("_digests"):
            if x.dtype != np.uint8 or not x.any(-1).all():
                raise ValueError(f"Invalid adaptation digests for {k}")
        elif x.dtype != np.float64 or not np.isfinite(x).all() or (np.abs(x) > 1).any():
            raise ValueError(f"Invalid adaptation rewards for {k}")
        elif (np.abs((5 * x[..., -1] - x[..., -2]) / 4) > 1 + 1e-12).any():
            raise ValueError(f"Impossible 12–20 second reward for {k}")
    _check_tracker(data["tracker_digests"])
    # The two panels can run concurrently. A complete inventory always requires the matching native record.
    if require_native or coverage_eval.path(i, PLAN).is_file():
        _compare_native(i, data)


def read(i, *, require_native=False):
    with np.load(path(i), allow_pickle=False) as raw:
        data = dict(raw)
    check(i, data, require_native=require_native)
    return data


def collect(pool, i, *, resume, replay):
    if replay and resume:
        raise ValueError("Replay must recompute every visit")
    dest = path(i)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(i)
        return
    original = read(i) if replay else None
    data = metadata(i)
    if replay:
        # Reconstruct each Tracker branch from birth and each goal path separately.
        records = pool.map(_replay, product(CASES, [i], data["starts"]))
    else:
        groups = batched(data["starts"], cohort.LIVES, strict=True)
        records = chain.from_iterable(pool.map(_batch, product(CASES, [i], groups)))
    dims = shapes()
    for k, rows in zip(ARRAYS, zip(*records, strict=True), strict=True):
        data[k] = np.stack(rows).reshape(dims[k])
    check(i, data)
    if replay:
        for k in ARRAYS:
            if not _same(original[k], data[k]):
                raise ValueError(f"Different adaptation replay for {i} {k}")
    else:
        archive.output(dest, **data)
    print("Replayed" if replay else "Measured", "changing practice adaptation", i, flush=True)


def validate():
    inventory = {path(i) for i in FITS}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Incomplete adaptation inventory")
    for i in FITS:
        for case in CASES:
            PLAN.model(case, i)
        read(i, require_native=True)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
