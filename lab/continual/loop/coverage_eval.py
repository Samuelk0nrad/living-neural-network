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
    guard_groups,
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

    def file_case(self, case):
        return coverage.compared(case, self != PLAN)

    def checkpoint(self, case, i):
        return coverage.path(self.file_case(case), i)

    def model(self, case, i):
        return duration.model(case, i) if case == "rank" else coverage.model(self.file_case(case), i)

    @property
    def anchors(self):
        return ANCHORS if self == PLAN else {**ANCHORS, "zero": archive.BODIES}

    @property
    def root(self):
        if self == PLAN:
            return coverage.ROOT
        if self == REFINEMENT:
            return coverage.REFINEMENT
        if self == RECOVERY:
            return coverage.RECOVERY
        if self == BATCHING:
            return coverage.BATCHING
        if self == CHANGING:
            return coverage.CHANGING
        raise ValueError("Unregistered coverage panel")


PLAN = _Plan()
REFINEMENT = _Plan("refinement", 1400000, ("parent", "lag", "focus", *coverage.FOLLOWUP))
RECOVERY = _Plan("recovery", 1430000, ("parent", "lag", "focus", *coverage.ATTACHED))
BATCHING = _Plan("batching", 1440000, ("parent", "lag", *coverage.GROUPING))
CHANGING = _Plan("changing", 1450000, ("parent", "lag", *coverage.CHANGES))
FITS = coverage.FITS
CASES = PLAN.cases
ANCHORS = {"zero": streaming.MAIN, "expert": anchors.EXPERTS}


def starts(i, plan=PLAN):
    return duration.starts(i, plan)


def path(i, plan=PLAN):
    if i not in FITS:
        raise ValueError("Unregistered native coverage fit")
    return plan.root / "trials" / f"{i}.npz"


def metadata(i, plan=PLAN):
    if FITS != duration.FITS or len(set(plan.cases)) != len(plan.cases) or plan.cases[:2] != ("rank", "parent"):
        raise ValueError("Unexpected coverage cases or training blocks")
    return duration.metadata(i, plan, checkpoint=plan.checkpoint) | {
        "study": plan.name,
        "zero_bodies": plan.anchors["zero"],
        "expert_bodies": anchors.EXPERTS,
        "anchor_fields": anchors.FIELDS,
        "anchor_interval_ms": 40,
    }


def shapes(plan=PLAN):
    return duration.shapes(plan) | {
        k: (len(bodies), len(archive.DELAYS), cohort.LIVES, len(anchors.FIELDS)) for k, bodies in plan.anchors.items()
    }


def _check_anchor(data, name, bodies, shape):
    a = data.get(name)
    if not isinstance(a, np.ndarray) or a.dtype != np.float64 or a.shape != shape or not np.isfinite(a).all():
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


def check(i, data, plan=PLAN):
    duration.check_values(metadata(i, plan), {k: v for k, v in data.items() if k not in ANCHORS}, plan)
    dims = shapes(plan)
    for k, bodies in plan.anchors.items():
        _check_anchor(data, k, bodies, dims[k])
    for k, bodies, axis in (("values", archive.BODIES, 1), ("lag", streaming.MAIN, 3)):
        counts = np.moveaxis(data[k][..., 3], axis, 0)
        if (counts > 500).any() or any(counts[j].any() for j, b in enumerate(bodies) if b not in statistics.FAILURES):
            raise ValueError("Impossible or unregistered event count")


def read(i, plan=PLAN):
    with np.load(path(i, plan), allow_pickle=False) as raw:
        data = dict(raw)
    check(i, data, plan)
    return data


def _risks(job):
    case, i, plan = job
    return guard_groups.group(plan.model(case, i), starts(i, plan))


def _references(job):
    body, delay, seeds = job
    rows = anchors.references(body, seeds, delay)
    if set(rows) != {k for k, names in REFINEMENT.anchors.items() if body in names}:
        raise ValueError("Unexpected reference support")
    return rows


def collect(pool, i, *, resume, replay, plan=PLAN):
    target = path(i, plan)
    if replay and resume:
        raise ValueError("Replay must recompute every visit")
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        read(i, plan)
        return
    original = read(i, plan) if replay else None
    data = metadata(i, plan)
    dims = shapes(plan)
    visit = partial(duration.measure, load=plan.model)
    # Queue the long stress tests first. All references run on separate
    # simulator instances and have no path to a controller or its training.
    risks = pool.map(_risks, product(plan.learned, [i], [plan]))
    reference = pool.map(visit, product(["rank"], [i], [None], data["starts"], [plan]))
    pairs = list(product(plan.anchors["zero"], archive.DELAYS))
    references = pool.map(_references, ((body, delay, data["starts"]) for body, delay in pairs))
    native = pool.map(visit, product(plan.cases, [i], archive.BODIES, archive.DELAYS, [plan]))
    ranked = tuple(np.stack(rows) for rows in zip(*reference, strict=True))
    for k, x in zip(utility.RISK, zip(ranked, *risks, strict=True), strict=True):
        data[k] = np.stack(x)
    data["values"] = np.stack(list(native)).reshape(dims["values"])
    refs = dict(zip(pairs, references, strict=True))
    for k, bodies in plan.anchors.items():
        data[k] = np.stack([refs[pair][k] for pair in product(bodies, archive.DELAYS)]).reshape(dims[k])
    check(i, data, plan)
    if replay:
        for k in dims:
            np.testing.assert_array_equal(original[k], data[k], err_msg=f"Different {plan.name} replay for {k}")
    else:
        archive.output(target, **data)
    print("Replayed" if replay else "Measured", plan.name, i, flush=True)


def validate(plan=PLAN):
    files = {path(i, plan) for i in FITS}
    if files != set((plan.root / "trials").rglob("*.npz")):
        raise ValueError(f"Incomplete native {plan.name} trial inventory")
    for i in FITS:
        for case in plan.learned:
            plan.model(case, i)
        read(i, plan)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def panel_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--refinement", action="store_true", help="Use the separately registered refinement panel")
    group.add_argument("--recovery", action="store_true", help="Compare the derivative of observations after a fall")
    group.add_argument("--batching", action="store_true", help="Compare different groupings of the same examples")
    group.add_argument("--changing", action="store_true", help="Test changes in motor effects and rewarded locations")


def selected_plan(args):
    if args.changing:
        return CHANGING
    if args.batching:
        return BATCHING
    return RECOVERY if args.recovery else REFINEMENT if args.refinement else PLAN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--resume", action="store_true")
    panel_options(parser)
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    plan = selected_plan(args)
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, resume=args.resume, replay=args.replay, plan=plan)


if __name__ == "__main__":
    main()
