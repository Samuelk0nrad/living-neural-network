"""An equal-duration, one-parent pilot. All interventions belong to the simulator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from types import SimpleNamespace

import numpy as np

from .. import ring
from . import (
    archive,
    batch_scale,
    cohort,
    coverage,
    coverage_curves,
    development,
    flight,
    guard_groups,
    guards,
    policy,
    preference,
)
from . import flight_budget as budget
from . import flight_budget_eval as panel
from . import flight_reversal as reversal

ROOT = cohort.FOLDER / "long-wiring"
TRAIN = cohort.TRAIN / "long-wiring-1240"
FIT = budget.DISCOVERY
UPDATES = budget.UPDATES
STEPS = (*batch_scale.MILESTONES.values(), UPDATES)
CONTROL = {k: v for k, v in zip(STEPS, batch_scale.TRAJECTORY, strict=True)}
TREATMENT = {k: f"both_{k}" for k in STEPS}
CASES = ("parent", "extended", *CONTROL.values(), *TREATMENT.values())
CONDITION = TREATMENT[UPDATES]
PILOT = SimpleNamespace(learned=(CONDITION,))
NATIVE = ("flight", "events", "native", "tracker", "goals")


def path(case):
    if case not in CASES:
        raise ValueError("Unexpected pilot controller")
    if case not in TREATMENT.values():
        return batch_scale.path(case)
    return ROOT / "models" / f"{case}-{FIT}.npz"


def file(i):
    panel.starts(i)
    return ROOT / "trials" / f"{i}.npz"


def model(case, *, saved=None):
    target = path(case)
    if case not in TREATMENT.values():
        if saved is not None:
            raise ValueError("Use the original long-run files")
        return batch_scale.model(case)
    net, info = policy.load(saved or target)
    expected = {
        "seed": FIT,
        "step": coverage.schedule("parent", FIT).updates,
        "sha256": archive.digest(path("parent")),
        "coverage": coverage.setting("both_changes"),
        "threads": 1,
        "execution": coverage.EXECUTION,
    }
    history = np.asarray(info["history"])
    step = next(s for s, k in TREATMENT.items() if k == case)
    if (
        info.get("source") != expected
        or info["recipe"] != asdict(budget.schedule(FIT))
        or info["step"] != step
        or net.count != 101640
        or history.shape != (step // coverage.REPORT, 9)
        or not np.isfinite(history).all()
        or not np.array_equal(history[:, 0], np.arange(coverage.REPORT, step + 1, coverage.REPORT))
        or (history[:, 7:] < 0).any()
        or (history[:, 7:] > 1).any()
    ):
        raise ValueError("Wrong pilot schedule, motor treatment, parent or checkpoint")
    return net


def fit(*, resume):
    import torch

    from . import train

    if not resume and (TRAIN.exists() or any(path(k).exists() for k in TREATMENT.values())):
        raise FileExistsError("Verify the existing pilot before resuming")
    model("parent")
    model("long_run")
    if not path(CONDITION).exists():
        torch.set_num_threads(1)
        if not torch.set_flush_denormal(True):
            raise RuntimeError("Physical practice requires denormal flushing")
        train.fit(
            budget.schedule(FIT),
            TRAIN,
            report=coverage.REPORT,
            initial=path("parent"),
            resume=resume,
            record_clipping=True,
            record_limits=True,
            coverage=coverage.setting("both_changes"),
        )
    for s, k in TREATMENT.items():
        src = TRAIN / f"step-{s}.npz"
        if not path(k).exists():
            model(k, saved=src)
            development.copy_once(src, path(k))
        model(k)
        print("Verified motor practice", s, flush=True)


def metadata(i):
    digests = [archive.digest(path(k)) for k in CASES]
    if len(set(digests)) != len(CASES):
        raise ValueError("Repeated pilot checkpoints")
    return {
        "version": 1,
        "fit": FIT,
        "starts": panel.starts(i),
        "sources": digests,
        "cases": CASES,
        "delays": archive.DELAYS,
        "tick_ms": 20,
        "change_tick": 500,
        "cycle_ms": 80,
        "modes": reversal.MODES,
        "fields": reversal.FIELDS,
        "bodies": archive.BODIES,
        "native_fields": coverage_curves.FIELDS,
        "flight_windows": flight.WINDOWS,
        "flight_fields": flight.FIELDS,
        "tracker_windows": guards.SWITCH,
        "families": ring.FAMILIES,
        "feedback": preference.FEEDBACK,
        "goal_windows": preference.WINDOWS,
    }


def measure(pool, i):
    seeds = panel.starts(i)
    trained = model(CONDITION)
    native = {
        (b, d): pool.submit(coverage_curves._job, (trained, b, seeds, d))
        for b in sorted(archive.BODIES, key=lambda x: x != "quad")
        for d in archive.DELAYS
    }
    trials = [pool.submit(flight.measure, CONDITION, trained, seeds, d, plan=PILOT) for d in archive.DELAYS]
    tracker = pool.submit(guard_groups._switched, trained, seeds, "tracker")
    goals = [pool.submit(guard_groups._reversed, trained, seeds, family) for family in ring.FAMILIES]
    paired = [pool.submit(reversal.measure, net, seeds, d) for net in map(model, CASES) for d in archive.DELAYS]
    scores, events = zip(*(f.result() for f in trials), strict=True)
    records = [f.result() for f in paired]
    return {
        "native": panel._stack(
            (native[k].result() for k in product(archive.BODIES, archive.DELAYS)), (len(archive.BODIES), 2)
        ),
        "flight": np.stack(scores),
        "events": np.stack(events),
        "tracker": tracker.result(),
        "goals": np.stack([f.result() for f in goals], axis=1),
        **{
            f"paired_{key}": panel._stack((r[key] for r in records), (len(CASES), 2))
            for key in ("frames", "events", "prefix")
        },
    }


def scores(data, k, d):
    args = [data["paired_" + s][CASES.index(k), archive.DELAYS.index(d)] for s in ("frames", "events", "prefix")]
    reversal.check(*args)
    return reversal.outcomes(*args[:2])


def check(i, data, *, match_controls=False):
    meta = metadata(i)
    shapes = {k: panel.shapes()[k][2:] for k in NATIVE}
    shapes.update(
        paired_frames=(len(CASES), 2, 2, 250, 8),
        paired_events=(len(CASES), 2, 2, 8, 1000),
        paired_prefix=(len(CASES), 2, 2, 32),
    )
    if set(data) != meta.keys() | shapes.keys() or any(not panel._same(data[k], v) for k, v in meta.items()):
        raise ValueError("Pilot sources or timing changed")
    for k, shape in shapes.items():
        dtype = {"paired_prefix": np.uint8, "events": bool, "paired_events": bool}.get(k, np.float64)
        if data[k].shape != shape or data[k].dtype != dtype or not np.isfinite(data[k]).all():
            raise ValueError(f"Incorrect pilot array {k}")
    x = data["native"]
    panel._check_native(x[None, None])
    flight._check_ticks(data["flight"], data["events"])
    if not panel._same(x[archive.BODIES.index(flight.BODY)][..., [0, 3]], data["flight"][..., 0, :2]):
        raise ValueError("Flight events or reward differ from the ordinary visit")
    if not np.allclose(x[archive.BODIES.index("tracker"), 0, :, 2], data["tracker"][:, -1], atol=1e-12, rtol=0):
        raise ValueError("Steady tracker differed from ordinary visit")
    if (
        (abs(data["tracker"]) > 1.00001).any()
        or (abs(data["goals"]) > 1.00001).any()
        or not panel._same(data["goals"][..., 0, 0], data["goals"][..., 1, 0])
    ):
        raise ValueError("Impossible pilot adaptation rewards")
    # The pilot has an independent archive. Only its final validation depends
    # on the matching discovery visits recorded by the replication.
    expected = {CONDITION: (data["flight"], data["events"])}
    if match_controls:
        ref = panel.read(i)
        for j, k in enumerate(budget.CASES):
            expected[k] = (ref["flight"][1, j], ref["events"][1, j])
    for key in CASES:
        for j, d in enumerate(archive.DELAYS):
            v = scores(data, key, d)
            if key in expected:
                f, e = expected[key]
                if not panel._same(v[0, :, reversal.FIELDS.index("reward")], f[j, :, 0, 0]) or not panel._same(
                    data["paired_events"][CASES.index(key), j, 0], e[j, :, :1000]
                ):
                    raise ValueError(f"Unchanged aircraft differs for {key} at {d} ms")


def read(i, *, match_controls=False):
    with np.load(file(i), allow_pickle=False) as raw:
        if len(set(raw.files)) != len(raw.files):
            raise ValueError("Repeated field in motor pilot archive")
        data = dict(raw)
    check(i, data, match_controls=match_controls)
    return data


def collect(pool, i, *, replay, resume):
    if file(i).exists() and not replay:
        if not resume:
            raise FileExistsError(file(i))
        read(i)
        return
    old = read(i) if replay else None
    data = metadata(i) | measure(pool, i)
    check(i, data)
    if replay:
        if any(not panel._same(data[k], old[k]) for k in data):
            raise ValueError(f"Different pilot replay for {i}")
    else:
        archive.output(file(i), **data)
    print("Replayed" if replay else "Measured", "long motor changes", i, flush=True)


def validate():
    inventory = {*(file(i) for i in budget.FITS), *(path(k) for k in TREATMENT.values())}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Different pilot inventory")
    for k in CASES:
        model(k)
    full = np.asarray(policy.load(path(CONDITION))[1]["history"])
    for k in TREATMENT.values():
        rows = np.asarray(policy.load(path(k))[1]["history"])
        np.testing.assert_array_equal(rows, full[: len(rows)])
    for i in budget.FITS:
        read(i, match_controls=True)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for k in ("train", "evaluate", "replay"):
        modes.add_argument("--" + k, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1 or args.replay and args.resume:
        parser.error("Use positive jobs and resume only during collection or training")
    if args.train:
        fit(resume=args.resume)
        return
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in budget.FITS:
            collect(pool, i, replay=args.replay, resume=args.resume)


if __name__ == "__main__":
    main()
