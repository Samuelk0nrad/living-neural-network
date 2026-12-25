"""Transfer frozen coverage controllers and a zero-command control to both MuJoCo suites."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

from . import archive, cohort, coverage, external, paired_transfer, statistics, unseen

ROOT = cohort.FOLDER / "coverage-transfer"
SUITES = {"standard": (external, 1310000), "large": (unseen, 1320000)}
CASES = ("idle", *coverage.ALL)
PAIRS = tuple((k, ref) for k in coverage.ALL for ref in ("parent", "idle") if k != ref)


def starts(suite, i):
    if suite not in SUITES or i not in coverage.FITS:
        raise ValueError("Unknown coverage transfer visit")
    first = SUITES[suite][1] + cohort.LIVES * coverage.FITS.index(i)
    return tuple(range(first, first + cohort.LIVES))


def path(suite, i):
    if suite not in SUITES or i not in coverage.FITS:
        raise ValueError("Unknown coverage transfer visit")
    return ROOT / f"{suite}-{i}.npz"


def identity(suite, i):
    seeds = starts(suite, i)
    if (
        coverage.FITS != cohort.FITS
        or CASES[:2] != ("idle", "parent")
        or len(set(CASES)) != len(CASES)
        or set(coverage.ALL).intersection(("rank", "rank40", "random"))
    ):
        raise ValueError("Unexpected coverage controllers or training blocks")
    # Idle has no checkpoint. Bind it to the implementation of external.drive
    # that sends zero on every actuator, including the first delayed command.
    sources = [external.__file__, *(coverage.path(k, i) for k in coverage.ALL)]
    return paired_transfer.metadata(suite, i, CASES, sources, seeds, SUITES[suite][0].TASKS)


def _zero(values):
    # Idle receives the same physical input at either latency. All four
    # fields must match, even on tasks that reward staying still.
    immediate, delayed = np.moveaxis(values, -3, 0)
    if np.any(values[..., 2]) or not np.array_equal(immediate, delayed):
        raise ValueError("Expected identical visits with zero motor power at both delays")


def _read(target, meta):
    data = paired_transfer.read(target, meta)
    _zero(data["values"][0])
    if not np.array_equal(data["actions"][0, :, 0], data["actions"][0, :, 1]):
        raise ValueError("Different zero-command or reward tapes at the two delays")
    return data


def read(suite, i):
    return _read(path(suite, i), identity(suite, i))


@lru_cache(maxsize=len(CASES))
def _network(case, i, digest):
    if case == "idle":
        if digest != archive.digest(external.__file__):
            raise ValueError("Changed zero-command implementation")
        return None
    net = coverage.model(case, i)
    if net.count != 101640 or archive.digest(coverage.path(case, i)) != digest:
        raise ValueError("Changed coverage transfer checkpoint")
    return net


def _visit(args):
    i, (case, digest), task, delay, seeds = args
    net = _network(case, i, digest)
    return tuple(zip(*(external.episode(task, s, delay, case, net) for s in seeds), strict=True))


def measure(pool, suite, i, *, resume, replay):
    target, meta = path(suite, i), identity(suite, i)
    if replay and resume:
        raise ValueError("Replay must recompute every visit")
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        _read(target, meta)
        return
    if replay:
        _read(target, meta)
        paired_transfer.measure(pool, target, meta, _visit, resume=False, replay=True)
        return
    # Validate the zero control before publishing a new record. The shared
    # transfer runner checks only the invariants common to every experiment.
    pending = target.with_suffix(".pending")
    if resume and pending.exists():
        _read(pending, meta)
        pending.replace(target)
        return
    paired_transfer.measure(pool, pending, meta, _visit, resume=False, replay=False)
    try:
        _read(pending, identity(suite, i))
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def validate():
    files = {path(s, i) for s, i in product(SUITES, coverage.FITS)}
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Unexpected coverage transfer inventory")
    for s, i in product(SUITES, coverage.FITS):
        read(s, i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def summarize(suite, values):
    benchmark = SUITES[suite][0]
    tasks, domains = benchmark.TASKS, tuple(benchmark.DOMAINS)
    shape = (len(coverage.FITS), len(CASES), len(tasks), len(archive.DELAYS), cohort.LIVES, len(external.COLUMNS))
    if values.shape != shape or values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError("Expected complete finite coverage transfer visits")
    _zero(values[:, 0])
    # Collapse delays and starts inside each fit before comparing controllers.
    scores = values[..., 0]
    task = scores.mean(axis=(3, 4))
    domain = np.stack([task[:, :, [d == name for d, _ in tasks]].mean(axis=2) for name in domains], axis=2)
    records = {}
    for j, k in enumerate(CASES):
        blocks = task[:, j].mean(axis=1)
        by_domain = domain[:, j].mean(axis=1)
        records[k] = {
            "mean": float(blocks.mean()),
            "blocks": blocks.tolist(),
            "equal_domains": float(by_domain.mean()),
            "domain_blocks": by_domain.tolist(),
            "tasks": task[:, j].mean(axis=0).tolist(),
            "domains": dict(zip(domains, domain[:, j].mean(axis=0).tolist(), strict=True)),
            "margins": scores[:, j].mean(axis=(0, 1, 3)).tolist(),
            "effort": float(values[:, j, ..., 2].mean()),
        }

    def contrast(k, ref, field):
        effect = statistics.effect(records[k][field], records[ref][field])
        del effect["p"]
        return effect

    tests = {
        f"{k}-{ref}": {"tasks": contrast(k, ref, "blocks"), "domains": contrast(k, ref, "domain_blocks")}
        for k, ref in PAIRS
    }
    return {"tasks": tasks, "domains": domains, "records": records, "comparisons": tests}


def summary():
    return {s: summarize(s, np.stack([read(s, i)["values"] for i in coverage.FITS])) for s in SUITES}


def results(study):
    from .tables import estimate, label, number, table

    n = len(coverage.FITS)

    def name(k):
        if k == "idle":
            return "Zero commands"
        return getattr(coverage, "LABELS", {}).get(k, k.replace("_", " ").capitalize())

    def row(k, r):
        return name(k), *(number(x, 6) for x in (r["mean"], r["equal_domains"], *r["margins"], r["effort"]))

    def contrast(k, ref, tests):
        pair = tests[f"{k}-{ref}"]
        row = [name(k) + " − " + name(ref)]
        for field in ("tasks", "domains"):
            row.extend((estimate(pair[field], 6), f"{pair[field]['positive']} / {n}"))
        return row

    parts = [
        "# Does broader practice transfer to another simulator?",
        "[Protocol](coverage-design.md) · [Overview](README.md)",
        (
            f"Each frozen controller faced {n * cohort.LIVES} starts per task at each motor delay. Each eight-second "
            "visit used the same initial conditions and anonymous wiring across methods and delays. Zero commands "
            "can earn reward on tasks such as balancing. Their effort and reward tapes must match at both delays."
        ),
        (
            "The main score gives every task one vote. The second score weights domains equally after averaging "
            "the tasks in each domain. Delay columns use equal task weights. For each comparison we paired the "
            f"controllers within each of {n} training runs and its eight starts. The 95% intervals resample those "
            "blocks 20,000 times. Wins count blocks with a strictly higher score. All comparisons are descriptive."
        ),
    ]
    for suite, title in (("standard", "Fourteen original tasks"), ("large", "Six tasks with larger bodies")):
        rows, tests = study[suite]["records"], study[suite]["comparisons"]
        benchmark = SUITES[suite][0]
        if (
            set(rows) != set(CASES)
            or set(tests) != {f"{k}-{ref}" for k, ref in PAIRS}
            or tuple(map(tuple, study[suite]["tasks"])) != benchmark.TASKS
            or tuple(study[suite]["domains"]) != tuple(benchmark.DOMAINS)
        ):
            raise ValueError("Unexpected controllers, comparisons or tasks in coverage transfer report")
        columns = "|".join(name(k) for k in CASES)
        parts.extend(
            [
                "## " + title,
                table(
                    "Controller|Equal tasks|Equal domains|0 ms|40 ms|Motor power",
                    (row(k, rows[k]) for k in CASES),
                ),
                table(
                    "Difference|Equal tasks [95% interval]|Wins|Equal domains [95% interval]|Wins",
                    (contrast(k, ref, tests) for k, ref in PAIRS),
                ),
                table(
                    "Domain|" + columns,
                    ((label(d), *(number(rows[k]["domains"][d], 6) for k in CASES)) for d in benchmark.DOMAINS),
                ),
                table(
                    "Task|" + columns,
                    (
                        (label(d) + " · " + label(t), *(number(rows[k]["tasks"][j], 6) for k in CASES))
                        for j, (d, t) in enumerate(benchmark.TASKS)
                    ),
                ),
            ]
        )
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("evaluate", "replay"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=coverage.FITS, default=coverage.FITS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    unseen.environment()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, suite in product(args.fits, SUITES):
            measure(pool, suite, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
