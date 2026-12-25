"""Paired CPU flight, retention and adaptation visits at two physical practice budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from types import SimpleNamespace

import numpy as np

from .. import ring, timed_goals
from . import (
    anchors,
    archive,
    cohort,
    coverage_curves,
    flight,
    guard_groups,
    guards,
    preference,
    rover_history,
    statistics,
)
from . import flight_budget as study

FIRST = 1500000
SOURCES = ("independent", "discovery")
REFERENCES = ("zero", "expert", "hover")
PLAN = SimpleNamespace(learned=study.CASES)
MODELS = (len(SOURCES), len(study.CASES))


def starts(i):
    if not isinstance(i, (int, np.integer)) or i not in study.FITS:
        raise ValueError("Expected an independent flight budget fit")
    first = FIRST + cohort.LIVES * study.FITS.index(i)
    return list(range(first, first + cohort.LIVES))


def path(i):
    starts(i)
    return study.ROOT / "trials" / f"{i}.npz"


def metadata(i):
    seeds = starts(i)
    i = int(i)
    if (
        study.FITS != tuple(range(1241, 1249))
        or study.DISCOVERY != 1240
        or study.CASES != ("parent", "extended", "long_run")
        or study.UPDATES != 16384
        or cohort.LIVES != 8
        or archive.DELAYS != (0, 40)
        or set(archive.BODIES)
        != {"polar", "arm", "raw_drone", "cartpole", "tracker", "quad", "rover", "tray", "crane", "tanks", "wheel"}
        or len(archive.BODIES) != 11
        or flight.BODY != "raw_drone"
        or flight.TICKS != (1000, 3000)
        or flight.WINDOWS != (20, 60)
        or flight.DT != 0.02
        or (anchors.TICKS, anchors.INTERVALS) != (2, 500)
        or timed_goals.CUT != 500
        or ring.FAMILIES != ("slide", "lattice", "rotors", "contact")
        or preference.FEEDBACK != ("true", "previous")
    ):
        raise ValueError("Flight budget protocol changed")
    fits = (i, study.DISCOVERY)
    files = [[study.path(case, fit) for case in study.CASES] for fit in fits]
    digests = [[archive.digest(p) for p in row] for row in files]
    if len({h for row in digests for h in row}) != np.prod(MODELS):
        raise ValueError("Flight budget comparisons require six distinct checkpoint files")
    return {
        "version": 1,
        "seed": i,
        "starts": seeds,
        "same_sign": np.array([flight.same_sign(s) for s in seeds]),
        "source_names": SOURCES,
        "source_fits": fits,
        "cases": study.CASES,
        "sources": digests,
        "body": flight.BODY,
        "tick_ms": 20,
        "command_ms": 40,
        "recovery_ticks": flight.DOWN_TICKS,
        "delays": archive.DELAYS,
        "windows": flight.WINDOWS,
        "fields": flight.FIELDS,
        "reference_cases": REFERENCES,
        "reference_fields": anchors.FIELDS,
        "bodies": archive.BODIES,
        "native_fields": coverage_curves.FIELDS,
        "saturation_threshold": rover_history.LIMIT,
        "tracker_fields": guards.SWITCH,
        "families": ring.FAMILIES,
        "feedback": preference.FEEDBACK,
        "goal_windows": preference.WINDOWS,
        "change_tick": timed_goals.CUT,
    }


def shapes():
    visits = (len(archive.DELAYS), cohort.LIVES)
    scores = (*visits, len(flight.WINDOWS), len(flight.FIELDS))
    refs = len(REFERENCES)
    return {
        "flight": (*MODELS, *scores),
        "events": (*MODELS, *visits, flight.TICKS[-1]),
        "references": (refs, *scores),
        "reference_events": (refs, *visits, flight.TICKS[-1]),
        "reference_native": (refs, *visits, len(anchors.FIELDS)),
        "native": (*MODELS, len(archive.BODIES), *visits, len(coverage_curves.FIELDS)),
        "tracker": (*MODELS, cohort.LIVES, len(guards.SWITCH)),
        "goals": (*MODELS, cohort.LIVES, len(ring.FAMILIES), len(preference.FEEDBACK), len(preference.WINDOWS)),
    }


def _references(seeds, delay):
    """Recreate all 20 s control prefixes on separate bodies without accessing the flight tape."""
    controls = anchors.references(flight.BODY, seeds, delay)
    if set(controls) != {"zero", "expert"}:
        raise ValueError("Missing physical flight reference")
    # Hover uses the public expert with its target fixed at launch, but the
    # ordinary 40 ms cable and real moving target still determine its score.
    frames = np.empty((anchors.INTERVALS, len(seeds)))
    hover = np.empty((len(seeds), len(anchors.FIELDS)))
    for j, seed in enumerate(seeds):
        visit = flight._Flight(seed)
        pending = np.zeros(visit.body.motors)
        first = anchors.INTERVALS
        for t in range(anchors.INTERVALS):
            issued = visit.control("hover")
            frames[t, j] = visit.body.step(pending if delay else issued, ticks=anchors.TICKS)
            pending = issued
            if visit.body.crashes:
                first = min(first, t + 1)
        hover[j, 1:] = visit.body.crashes, first * anchors.TICKS * flight.DT
    hover[:, 0] = np.repeat(0.5 * (frames[::2] + frames[1::2]), 4, axis=0).mean(axis=0)
    controls["hover"] = hover
    return np.stack([controls[k] for k in REFERENCES])


def _stack(rows, axes):
    values = np.stack(list(rows))
    return values.reshape(*axes, *values.shape[1:])


def measure(pool, i):
    """Each call constructs fresh controller states and worlds, including on replay."""
    seeds = starts(i)
    models = [(k, study.model(k, fit)) for fit, k in product((i, study.DISCOVERY), study.CASES)]
    # Start expensive four-rotor jobs first, restoring the registered body order on output.
    native = {
        (j, b, d): pool.submit(coverage_curves._job, (net, b, seeds, d))
        for b in sorted(archive.BODIES, key=lambda name: name != "quad")
        for j, (_, net) in enumerate(models)
        for d in archive.DELAYS
    }
    pilots = models + [(ref, None) for ref in REFERENCES]
    flights = [pool.submit(flight.measure, k, net, seeds, d, plan=PLAN) for k, net in pilots for d in archive.DELAYS]
    controls = [pool.submit(_references, seeds, d) for d in archive.DELAYS]
    tracker = [pool.submit(guard_groups._switched, net, seeds, "tracker") for _, net in models]
    goals = [pool.submit(guard_groups._reversed, net, seeds, family) for _, net in models for family in ring.FAMILIES]
    n = len(archive.DELAYS)
    cut = len(models) * n
    rows, events = zip(*(f.result() for f in flights), strict=True)
    order = product(range(len(models)), archive.BODIES, archive.DELAYS)
    return {
        "flight": _stack(rows[:cut], (*MODELS, n)),
        "events": _stack(events[:cut], (*MODELS, n)),
        "references": _stack(rows[cut:], (len(REFERENCES), n)),
        "reference_events": _stack(events[cut:], (len(REFERENCES), n)),
        "reference_native": np.stack([f.result() for f in controls], axis=1),
        "native": _stack((native[key].result() for key in order), (*MODELS, len(archive.BODIES), n)),
        "tracker": _stack((f.result() for f in tracker), MODELS),
        "goals": _stack((f.result() for f in goals), (*MODELS, len(ring.FAMILIES))).swapaxes(2, 3),
    }


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _check_native(native):
    crashes, power, saturation = np.moveaxis(native[..., 3:], -1, 0)
    bound = rover_history.LIMIT**2
    if (
        (abs(native[..., :3]) > 1.00001).any()
        or (crashes < 0).any()
        or (crashes > 500).any()
        or (crashes % 1).any()
        or any(crashes[:, :, j].any() for j, b in enumerate(archive.BODIES) if b not in statistics.FAILURES)
        or (power < 0).any()
        or (power > 1.00001).any()
        or (saturation < 0).any()
        or (saturation > 1).any()
        or (power < saturation * bound - 1e-6).any()
        or (power > saturation + (1 - saturation) * bound + 1e-6).any()
    ):
        raise ValueError("Invalid native reward, crash count or command measurement")


def check(i, data):
    meta, dims = metadata(i), shapes()
    if set(data) != meta.keys() | dims.keys() or any(not _same(data[k], v) for k, v in meta.items()):
        raise ValueError("Changed flight budget sources, starts, signs or registration")
    for key, shape in dims.items():
        dtype = np.bool_ if key in ("events", "reference_events") else np.float64
        a = data[key]
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"Invalid flight budget array {key}")
    flight._check_ticks(data["flight"], data["events"])
    flight._check_ticks(data["references"], data["reference_events"])
    for key in ("references", "reference_events", "reference_native"):
        zero = data[key][REFERENCES.index("zero")]
        if not _same(zero[0], zero[1]):
            raise ValueError("Delaying zero commands changed a reference")
    native = data["native"]
    _check_native(native)
    plane = native[:, :, archive.BODIES.index(flight.BODY)]
    if not _same(plane[..., [0, 3]], data["flight"][..., 0, :2]):
        raise ValueError("Flight prefix differs from native rollout")
    refs = data["references"][..., 0, :]
    short = data["reference_native"]
    # First event time in the native reference ends at a command boundary.
    first = (np.rint(refs[..., 2] / flight.DT) + 1) // 2
    if not _same(refs[..., :2], short[..., :2]) or not _same(first * 0.04, short[..., 2]):
        raise ValueError("Flight prefix differs from native reference")
    tracker, goals = data["tracker"], data["goals"]
    if (abs(tracker) > 1.00001).any() or (abs(goals) > 1.00001).any():
        raise ValueError("Impossible adaptation rewards")
    if not _same(goals[..., 0, 0], goals[..., 1, 0]):
        raise ValueError("Feedback changed scores before the hidden reversal")
    # Tracker covers the same final 125 cycles. The native calculation
    # repeats each cycle over four physics ticks before reducing by start.
    steady = native[:, :, archive.BODIES.index("tracker"), 0, :, archive.RESULTS.index("late")]
    if not np.allclose(steady, tracker[..., guards.SWITCH.index("steady_late")], rtol=0, atol=1e-12):
        raise ValueError("Steady tracker differs from the native zero-delay visit")


def read(i):
    with np.load(path(i), allow_pickle=False) as raw:
        data = dict(raw)
        if len(data) != len(raw.files):
            raise ValueError("Duplicate flight budget fields")
    check(i, data)
    return data


def collect(pool, i, *, resume, replay):
    dest = path(i)
    if resume and replay:
        raise ValueError("Replay must recompute every visit")
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(i)
        return
    previous = read(i) if replay else None
    data = metadata(i) | measure(pool, i)
    check(i, data)
    if replay:
        for k, v in data.items():
            if not _same(previous[k], v):
                raise ValueError(f"Different flight budget replay for {i} in {k}")
    else:
        archive.output(dest, **data)
    print("Replayed" if replay else "Measured", "flight budget", i, flush=True)


def validate():
    files = {path(i) for i in study.FITS}
    if set((study.ROOT / "trials").rglob("*.npz")) != files:
        raise ValueError("Incomplete or unexpected flight budget trial inventory")
    for fit, case in product((*study.FITS, study.DISCOVERY), study.CASES):
        study.model(case, fit)
    for i in study.FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--fits", nargs="+", type=int, choices=study.FITS, default=study.FITS)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.fits)) != len(args.fits) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
