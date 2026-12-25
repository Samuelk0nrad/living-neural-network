"""Use the same full-rate controller on every body, with independent complete replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from .. import motion_check, ring
from . import archive, coverage_curves, demo_feedback, guard_groups, guards, preference
from . import demo_training as study
from . import flight_budget_eval as budget

DEVELOPMENT = tuple(range(1280000, 1280024))
REHEARSAL = tuple(range(1510000, 1510096))
WIRES = ("polar", "tanks", "rover")
TIMES = ("feedback", "memory", "command", "observation")
BATCH = 8


def blocks(fresh):
    starts = REHEARSAL if fresh else DEVELOPMENT
    return tuple(starts[j : j + BATCH] for j in range(0, len(starts), BATCH))


def path(case, fresh, index):
    study.path(case)
    if type(fresh) is not bool or index not in range(len(blocks(fresh))):
        raise ValueError("Unexpected demonstration block")
    return study.ROOT / ("rehearsal" if fresh else "development") / f"{case}-{index:02}.npz"


def _metadata(case, fresh, index):
    path(case, fresh, index)
    data = {
        "version": 1,
        "case": case,
        "checkpoint": archive.digest(study.path(case)),
        "starts": blocks(fresh)[index],
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "native_fields": coverage_curves.FIELDS,
        "wires": WIRES,
        "tracker_fields": guards.SWITCH,
        "families": ring.FAMILIES,
        "feedback": preference.FEEDBACK,
        "goal_windows": preference.WINDOWS,
        "switch_ms": 10000,
        "motor_ms": 40,
        "tick_ms": 20,
    }
    if fresh:
        from .demo_selection import LOCK

        data.update(lock=archive.digest(LOCK), events=TIMES)
    return data


def _wire(net, seeds, name):
    """Only the physical command changes sign. Leave the copy inside memory alone."""

    def trace(wire):
        worlds = [motion_check.body(name, s) for s in seeds]
        if any(w.motors != 2 for w in worlds):
            raise ValueError("Expected two independent motor wires")
        count = 0

        def step(commands):
            nonlocal count
            actual = commands.copy()
            if wire is not None and count >= 250:
                actual[:, wire] *= -1
            count += 1
            return np.array([w.step(u, ticks=2) for w, u in zip(worlds, actual, strict=True)])

        out = guard_groups._visit(net, seeds, worlds, generated_step=step)
        if count != 500:
            raise ValueError("Unexpected physical controller rate")
        return out

    runs = [trace(w) for w in (None, 0, 1)]
    for scores in runs[1:]:
        np.testing.assert_array_equal(scores[:, :125], runs[0][:, :125])
    return np.stack([s[:, 125:].mean(1) for s in runs], axis=1)


def _events(net, seed):
    visit = demo_feedback.audit(net, seed)
    same = demo_feedback.audit(net, seed, previous=False)
    if any(v is not None for v in same.first_ms.values()):
        raise ValueError("Identical controls diverged")
    for field in ("scores", "observations", "feedback", "commands"):
        a, b = getattr(visit, field), getattr(same, field)
        if not budget._same(a[0], b[0]) or not budget._same(*b):
            raise ValueError("The truthful trajectory changed after a restart")
    return [(-1 if (v := visit.first_ms[k]) is None else v) for k in TIMES], preference.windows(visit.scores)


def measure(pool, net, seeds, fresh):
    native = {
        (b, d): pool.submit(coverage_curves._job, (net, b, seeds, d))
        for b in sorted(archive.BODIES, key=lambda x: x != "quad")
        for d in archive.DELAYS
    }
    tracker = pool.submit(guard_groups._switched, net, seeds, "tracker")
    goals = [pool.submit(guard_groups._reversed, net, seeds, fam) for fam in ring.FAMILIES]
    wires = [pool.submit(_wire, net, seeds, b) for b in WIRES]
    extra = [pool.submit(_events, net, s) for s in seeds] if fresh else []
    result = {
        "native": budget._stack(
            (native[k].result() for k in product(archive.BODIES, archive.DELAYS)), (len(archive.BODIES), 2)
        ),
        "tracker": tracker.result(),
        "goals": np.stack([f.result() for f in goals], axis=1),
        "single": np.stack([f.result() for f in wires], axis=1),
    }
    if fresh:
        times, scores = zip(*(f.result() for f in extra), strict=True)
        result["event_ms"] = np.asarray(times, dtype=np.int32)
        np.testing.assert_array_equal(np.stack(scores), result["goals"][:, ring.FAMILIES.index("slide")])
    return result


def check(case, fresh, index, data):
    meta = _metadata(case, fresh, index)
    shapes = {
        "native": (11, 2, BATCH, 6),
        "tracker": (BATCH, 4),
        "goals": (BATCH, 4, 2, 3),
        "single": (BATCH, 3, 3),
    }
    if fresh:
        shapes["event_ms"] = (BATCH, 4)
    if set(data) != meta.keys() | shapes.keys() or any(not budget._same(data[k], v) for k, v in meta.items()):
        raise ValueError("Demonstration file, fields or starts changed")
    for k, shape in shapes.items():
        a = data[k]
        if a.shape != shape or a.dtype != (np.int32 if k == "event_ms" else np.float64) or not np.isfinite(a).all():
            raise ValueError(f"Bad demonstration array {k}")
    native = data["native"]
    budget._check_native(native[None, None])
    if any((abs(data[k]) > 1.00001).any() for k in ("tracker", "goals", "single")):
        raise ValueError("Outside reward range")
    if not budget._same(data["goals"][..., 0, 0], data["goals"][..., 1, 0]):
        raise ValueError("Feedback changed scores before the target moved")
    for j, b in enumerate((*WIRES, "tracker")):
        same = data["single"][:, j, 0] if j < len(WIRES) else data["tracker"][:, guards.SWITCH.index("steady_late")]
        if not np.allclose(
            native[archive.BODIES.index(b), 0, :, archive.RESULTS.index("late")], same, rtol=0, atol=1e-12
        ):
            raise ValueError("Steady motor control changed")
    if fresh:
        times = data["event_ms"]
        present = times[times != -1]
        rows = np.where(times == -1, np.inf, times)
        if (
            ((present % 40 != 0) | (present < 10040) | (present >= 20000)).any()
            or (rows[:, :3] > rows[:, 1:]).any()
            or (rows[:, 2] + 40 > rows[:, 3]).any()
        ):
            raise ValueError("Impossible feedback, memory, motor or observation time")
        # A change in *reported* reward alone cannot change the true score.
        # The changed command must arrive strictly before the end of the window.
        slider = data["goals"][:, ring.FAMILIES.index("slide")]
        for end, window in ((12000, "first_two"), (20000, "last_ten")):
            same = slider[rows[:, 2] >= end, :, preference.WINDOWS.index(window)]
            if not np.array_equal(same[:, 0], same[:, 1]):
                raise ValueError("Slider score changed before the first different command")
    return {k: data[k] for k in shapes}


def read(case, fresh, index):
    with np.load(path(case, fresh, index), allow_pickle=False) as data:
        return check(case, fresh, index, dict(data))


def rows(case, fresh=False):
    chunks = [read(case, fresh, j) for j in range(len(blocks(fresh)))]
    return {k: np.concatenate([chunk[k] for chunk in chunks], axis=2 if k == "native" else 0) for k in chunks[0]}


def collect(pool, case, *, fresh, replay, resume):
    if fresh:
        from .demo_selection import selected_file

        if case not in (study.PARENT, selected_file(verify=True)):
            raise ValueError("Rehearse only the locked file and the fixed reference")
    net = study.model(case)
    for index, seeds in enumerate(blocks(fresh)):
        target = path(case, fresh, index)
        if replay:
            previous = read(case, fresh, index)
        elif target.exists():
            if not resume:
                raise FileExistsError(target)
            read(case, fresh, index)
            continue
        data = _metadata(case, fresh, index) | measure(pool, net, list(seeds), fresh)
        tested = check(case, fresh, index, data)
        if replay:
            for k, v in previous.items():
                if not budget._same(tested[k], v):
                    raise ValueError(f"Non-reproducible {k} in {target}")
        else:
            archive.output(target, **data)
        print("Replayed" if replay else "Measured", target.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--development", nargs="+", choices=study.CASES)
    source.add_argument("--rehearsal", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.rehearsal:
        from .demo_selection import selected_file

        cases = tuple(dict.fromkeys((study.PARENT, selected_file(verify=True))))
    else:
        cases = args.development
    if len(set(cases)) != len(cases) or args.jobs < 1:
        parser.error("Use distinct controllers and at least one worker")
    with ProcessPoolExecutor(args.jobs) as pool:
        for case in cases:
            collect(pool, case, fresh=args.rehearsal, replay=args.replay, resume=args.resume)


if __name__ == "__main__":
    main()
