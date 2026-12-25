"""Paired native coverage trials with unchanged historical guards and physical references."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import product

import numpy as np

from . import (
    anchors,
    archive,
    cohort,
    coverage,
    duration,
    statistics,
    streaming,
    utility,
)


@dataclass(frozen=True)
class _Plan:
    """Only the shared duration panel's sampling and controller axes apply here."""

    name: str = "coverage"
    first: int = 1300000
    learned: tuple = coverage.ALL

    @property
    def cases(self):
        return ("rank", *self.learned)


PLAN = _Plan()
FITS = coverage.FITS
CASES = PLAN.cases
ANCHORS = {"zero": streaming.MAIN, "expert": anchors.EXPERTS}


def starts(i):
    return duration.starts(i, PLAN)


def path(i):
    if i not in FITS:
        raise ValueError("Unregistered native coverage fit")
    return coverage.ROOT / "trials" / f"{i}.npz"


def metadata(i):
    if FITS != duration.FITS or len(set(CASES)) != len(CASES) or CASES[:2] != ("rank", "parent"):
        raise ValueError("Unexpected coverage cases or training blocks")
    return duration.metadata(i, PLAN, checkpoint=coverage.path) | {
        "study": PLAN.name,
        "zero_bodies": streaming.MAIN,
        "expert_bodies": anchors.EXPERTS,
        "anchor_fields": anchors.FIELDS,
        "anchor_interval_ms": 40,
    }


def shapes():
    return duration.shapes(PLAN) | {
        k: (len(bodies), len(archive.DELAYS), cohort.LIVES, len(anchors.FIELDS)) for k, bodies in ANCHORS.items()
    }


def _check_anchor(data, name, bodies):
    a = data.get(name)
    if not isinstance(a, np.ndarray) or a.dtype != np.float64 or a.shape != shapes()[name] or not np.isfinite(a).all():
        raise ValueError(f"Missing or invalid {name} rows")
    rewards, counts, seconds = np.moveaxis(a, -1, 0)
    first = np.rint(seconds / 0.04)
    if (
        (abs(rewards) > 1.00001).any()
        or (counts < 0).any()
        or (counts % 1).any()
        or (first < 1).any()
        or (first > 500).any()
        or not np.allclose(seconds, first * 0.04, atol=1e-12, rtol=0)
        or (first[counts == 0] != 500).any()
        or (first + counts > 501).any()
        or any(counts[j].any() for j, b in enumerate(bodies) if b not in statistics.FAILURES)
    ):
        raise ValueError(f"Impossible {name} reward, failure count or first event")
    if name == "zero" and not np.array_equal(a[:, 0], a[:, 1]):
        raise ValueError("Delaying an all-zero command changed the trajectory")


def check(i, data):
    duration.check_values(metadata(i), {k: v for k, v in data.items() if k not in ANCHORS}, PLAN)
    for k, bodies in ANCHORS.items():
        _check_anchor(data, k, bodies)
    for k, bodies, axis in (("values", archive.BODIES, 1), ("lag", streaming.MAIN, 3)):
        counts = np.moveaxis(data[k][..., 3], axis, 0)
        if (counts > 500).any() or any(counts[j].any() for j, b in enumerate(bodies) if b not in statistics.FAILURES):
            raise ValueError("Impossible or unregistered event count")


def read(i):
    with np.load(path(i), allow_pickle=False) as raw:
        data = dict(raw)
    check(i, data)
    return data


def _model(case, i):
    return duration.model(case, i) if case == "rank" else coverage.model(case, i)


def _references(job):
    body, delay, seeds = job
    rows = anchors.references(body, seeds, delay)
    if set(rows) != {k for k, names in ANCHORS.items() if body in names}:
        raise ValueError("Unexpected reference support")
    return rows


def collect(pool, i, *, resume, replay):
    target = path(i)
    if replay and resume:
        raise ValueError("Replay must recompute every visit")
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        read(i)
        return
    original = read(i) if replay else None
    data = metadata(i)
    dims = shapes()
    visit = partial(duration.measure, load=_model)
    # Queue the long stress tests first. All references run on separate
    # simulator instances and have no path to a controller or its training.
    risks = pool.map(visit, product(CASES, [i], [None], data["starts"], [PLAN]))
    pairs = list(product(streaming.MAIN, archive.DELAYS))
    references = pool.map(_references, ((body, delay, data["starts"]) for body, delay in pairs))
    native = pool.map(visit, product(CASES, [i], archive.BODIES, archive.DELAYS, [PLAN]))
    for k, x in zip(utility.RISK, zip(*risks, strict=True), strict=True):
        data[k] = np.stack(x).reshape(dims[k])
    data["values"] = np.stack(list(native)).reshape(dims["values"])
    refs = dict(zip(pairs, references, strict=True))
    for k, bodies in ANCHORS.items():
        data[k] = np.stack([refs[pair][k] for pair in product(bodies, archive.DELAYS)]).reshape(dims[k])
    check(i, data)
    if replay:
        for k in dims:
            np.testing.assert_array_equal(original[k], data[k], err_msg="Different coverage replay for " + k)
    else:
        archive.output(target, **data)
    print("Replayed" if replay else "Measured", PLAN.name, i, flush=True)


def validate():
    files = {path(i) for i in FITS}
    if files != set((coverage.ROOT / "trials").rglob("*.npz")):
        raise ValueError("Incomplete native coverage trial inventory")
    for i in FITS:
        for case in PLAN.learned:
            coverage.model(case, i)
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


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
