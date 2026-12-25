"""Paired eight-second visits in two independent simulator suites after lifetime training."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

from . import archive, capacity, cohort, external, lifetime, paired_transfer, unseen

ROOT = cohort.FOLDER / "lifetime-transfer"
SUITES = {"standard": (external, 1231000), "large": (unseen, 1232000)}


def starts(suite, i):
    first = SUITES[suite][1] + cohort.LIVES * lifetime.FITS.index(i)
    return tuple(range(first, first + cohort.LIVES))


def path(suite, i):
    if suite not in SUITES or i not in lifetime.FITS:
        raise ValueError("Unknown lifetime transfer visit")
    return ROOT / f"{suite}-{i}.npz"


def identity(suite, i):
    return paired_transfer.metadata(
        suite,
        i,
        lifetime.ALL,
        [lifetime.path(k, i) for k in lifetime.ALL],
        starts(suite, i),
        SUITES[suite][0].TASKS,
    )


def read(suite, i):
    return paired_transfer.read(path(suite, i), identity(suite, i))


@lru_cache(maxsize=len(lifetime.ALL))
def _network(case, i, digest):
    net = lifetime.model(case, i)
    if net.count != (101640 if case == "longer" else 399880) or archive.digest(lifetime.path(case, i)) != digest:
        raise ValueError("Changed lifetime transfer checkpoint")
    return net


def _visit(args):
    i, (case, digest), task, delay, seeds = args
    net = _network(case, i, digest)
    return tuple(zip(*(external.episode(task, s, delay, case, net) for s in seeds), strict=True))


def measure(pool, suite, i, *, resume, replay):
    paired_transfer.measure(pool, path(suite, i), identity(suite, i), _visit, resume=resume, replay=replay)


def validate():
    files = {path(s, i) for s, i in product(SUITES, lifetime.FITS)}
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Unexpected lifetime transfer inventory")
    for s, i in product(SUITES, lifetime.FITS):
        read(s, i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def summarize(suite, values):
    tasks = SUITES[suite][0].TASKS
    shape = (
        len(lifetime.FITS),
        len(lifetime.ALL),
        len(tasks),
        len(archive.DELAYS),
        cohort.LIVES,
        len(external.COLUMNS),
    )
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError("Expected complete lifetime transfer visits")
    # Keep one vote per task. The established domain-weighted score is also shown.
    rows = {}
    scores = {}
    for j, key in enumerate(lifetime.ALL):
        a = values[:, j, ..., 0]
        scores[key] = a.mean((1, 2, 3))
        by_task = a.mean((0, 2, 3))
        domains = {name: float(by_task[[d == name for d, _ in tasks]].mean()) for name in SUITES[suite][0].DOMAINS}
        rows[key] = {
            "mean": float(scores[key].mean()),
            "tasks": by_task.tolist(),
            "domains": domains,
            "equal_domains": float(np.mean(list(domains.values()))),
            "blocks": scores[key].tolist(),
        }
    changes = capacity._family({k: scores[k] - scores["s64"] for k in lifetime.TRAIN[1:]})
    return {
        "tasks": tasks,
        "records": rows,
        "comparisons": {
            k: {f: v for f, v in r.items() if f not in ("p", "adjusted", "passed")} for k, r in changes.items()
        },
    }


def summary():
    return {s: summarize(s, np.stack([read(s, i)["values"] for i in lifetime.FITS])) for s in SUITES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("evaluate", "replay"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=lifetime.FITS, default=lifetime.FITS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    unseen.environment()
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, s in product(args.fits, SUITES):
            measure(pool, s, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
