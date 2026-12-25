"""Transfer frozen coverage controllers and a zero-command control to both MuJoCo suites."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import product

import numpy as np

from . import archive, cohort, coverage, external, paired_transfer, statistics, unseen

ROOT = cohort.FOLDER / "coverage-transfer"
SUITES = {"standard": (external, 1310000), "large": (unseen, 1320000)}
CASES = ("idle", *coverage.ALL)
PAIRS = tuple((k, ref) for k in coverage.ALL for ref in ("parent", "idle") if k != ref)
REFINEMENT_ROOT = cohort.FOLDER / "refinement-transfer"
REFINEMENT_STARTS = {"standard": 1410000, "large": 1420000}
REFINEMENT_CASES = ("idle", "parent", "lag", "focus", *coverage.FOLLOWUP)
REFINEMENT_PAIRS = tuple((k, ref) for k in REFINEMENT_CASES[1:] for ref in ("parent", "idle") if k != ref) + (
    ("varied", "preserve"),
)


def starts(suite, i, *, refinement=False):
    if suite not in SUITES or i not in coverage.FITS:
        raise ValueError("Unknown coverage transfer visit")
    base = REFINEMENT_STARTS[suite] if refinement else SUITES[suite][1]
    first = base + cohort.LIVES * coverage.FITS.index(i)
    return tuple(range(first, first + cohort.LIVES))


def path(suite, i, *, refinement=False):
    if suite not in SUITES or i not in coverage.FITS:
        raise ValueError("Unknown coverage transfer visit")
    return (REFINEMENT_ROOT if refinement else ROOT) / f"{suite}-{i}.npz"


def identity(suite, i, *, refinement=False):
    seeds = starts(suite, i, refinement=refinement)
    cases = REFINEMENT_CASES if refinement else CASES
    if (
        coverage.FITS != cohort.FITS
        or cases[:2] != ("idle", "parent")
        or len(set(cases)) != len(cases)
        or set(cases).intersection(("rank", "rank40", "random"))
    ):
        raise ValueError("Unexpected coverage controllers or training blocks")
    # Idle has no checkpoint. Bind it to the implementation of external.drive
    # that sends zero on every actuator, including the first delayed command.
    sources = [external.__file__, *(coverage.path(coverage.compared(k, refinement), i) for k in cases[1:])]
    return paired_transfer.metadata(suite, i, cases, sources, seeds, SUITES[suite][0].TASKS)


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


def read(suite, i, *, refinement=False):
    return _read(path(suite, i, refinement=refinement), identity(suite, i, refinement=refinement))


@lru_cache(maxsize=max(len(CASES), len(REFINEMENT_CASES)))
def _network(case, i, digest):
    if case == "idle":
        if digest != archive.digest(external.__file__):
            raise ValueError("Changed zero-command implementation")
        return None
    net = coverage.model(case, i)
    if net.count != 101640 or archive.digest(coverage.path(case, i)) != digest:
        raise ValueError("Changed coverage transfer checkpoint")
    return net


def _visit(args, *, refinement=False):
    i, (case, digest), task, delay, seeds = args
    net = _network(coverage.compared(case, refinement), i, digest)
    return tuple(zip(*(external.episode(task, s, delay, case, net) for s in seeds), strict=True))


def measure(pool, suite, i, *, resume, replay, refinement=False):
    target, meta = path(suite, i, refinement=refinement), identity(suite, i, refinement=refinement)
    if replay and resume:
        raise ValueError("Replay must recompute every visit")
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        _read(target, meta)
        return
    visit = partial(_visit, refinement=refinement)
    if replay:
        _read(target, meta)
        paired_transfer.measure(pool, target, meta, visit, resume=False, replay=True)
        return
    # Validate the zero control before publishing a new record. The shared
    # transfer runner checks only the invariants common to every experiment.
    pending = target.with_suffix(".pending")
    if resume and pending.exists():
        _read(pending, meta)
        pending.replace(target)
        return
    paired_transfer.measure(pool, pending, meta, visit, resume=False, replay=False)
    try:
        _read(pending, identity(suite, i, refinement=refinement))
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def validate(*, refinement=False):
    root = REFINEMENT_ROOT if refinement else ROOT
    files = {path(s, i, refinement=refinement) for s, i in product(SUITES, coverage.FITS)}
    if files != set(root.rglob("*.npz")):
        raise ValueError("Unexpected coverage transfer inventory")
    for s, i in product(SUITES, coverage.FITS):
        read(s, i, refinement=refinement)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def summarize(suite, values, *, refinement=False):
    cases, pairs = (REFINEMENT_CASES, REFINEMENT_PAIRS) if refinement else (CASES, PAIRS)
    benchmark = SUITES[suite][0]
    tasks, domains = benchmark.TASKS, tuple(benchmark.DOMAINS)
    shape = (len(coverage.FITS), len(cases), len(tasks), len(archive.DELAYS), cohort.LIVES, len(external.COLUMNS))
    if values.shape != shape or values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError("Expected complete finite coverage transfer visits")
    _zero(values[:, 0])
    # Collapse delays and starts inside each fit before comparing controllers.
    scores = values[..., 0]
    task = scores.mean(axis=(3, 4))
    domain = np.stack([task[:, :, [d == name for d, _ in tasks]].mean(axis=2) for name in domains], axis=2)
    records = {}
    for j, k in enumerate(cases):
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
        if refinement:
            # Keep delay and task views paired within each independent fit.
            by_delay = scores[:, j].mean(axis=-1)
            records[k].update(
                task_delay_blocks=by_delay.tolist(),
                task_margins=by_delay.mean(axis=0).tolist(),
                task_blocks=task[:, j].tolist(),
                delay_blocks=by_delay.mean(axis=1).tolist(),
            )

    def contrast(k, ref, field):
        effect = statistics.effect(records[k][field], records[ref][field])
        del effect["p"]
        return effect

    tests = {
        f"{k}-{ref}": {"tasks": contrast(k, ref, "blocks"), "domains": contrast(k, ref, "domain_blocks")}
        for k, ref in pairs
    }
    return {"tasks": tasks, "domains": domains, "records": records, "comparisons": tests}


def summary(*, refinement=False):
    return {
        s: summarize(
            s, np.stack([read(s, i, refinement=refinement)["values"] for i in coverage.FITS]), refinement=refinement
        )
        for s in SUITES
    }


def results(study, *, refinement=False):
    from .tables import estimate, label, number, table

    n = len(coverage.FITS)
    cases, pairs = (REFINEMENT_CASES, REFINEMENT_PAIRS) if refinement else (CASES, PAIRS)

    def name(k):
        if k == "idle":
            return "Zero commands"
        if refinement and k == "parent":
            return "Long Changing"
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
        "# Does practicing different mechanisms improve transfer?"
        if refinement
        else "# Does broader practice transfer to another simulator?",
        "[Protocol](refinement-design.md) · [Overview](README.md)"
        if refinement
        else "[Protocol](coverage-design.md) · [Overview](README.md)",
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
    if refinement:
        parts.append(
            "Lag and Focus use the [matched GPU controls](device-design.md). The registered transfer test compares Varied with Preserve on the mean of the fourteen original "
            "tasks. The [refinement study](refinement.md) evaluates that comparison together with the other "
            "seven planned tests. The larger bodies provide a separate exploratory check."
        )
    for suite, title in (("standard", "Fourteen original tasks"), ("large", "Six tasks with larger bodies")):
        rows, tests = study[suite]["records"], study[suite]["comparisons"]
        benchmark = SUITES[suite][0]
        if (
            set(rows) != set(cases)
            or set(tests) != {f"{k}-{ref}" for k, ref in pairs}
            or tuple(map(tuple, study[suite]["tasks"])) != benchmark.TASKS
            or tuple(study[suite]["domains"]) != tuple(benchmark.DOMAINS)
        ):
            raise ValueError("Unexpected controllers, comparisons or tasks in coverage transfer report")
        columns = "|".join(name(k) for k in cases)
        parts.extend(
            [
                "## " + title,
                table(
                    "Controller|Equal tasks|Equal domains|0 ms|40 ms|Motor power",
                    (row(k, rows[k]) for k in cases),
                ),
                table(
                    "Difference|Equal tasks [95% interval]|Wins|Equal domains [95% interval]|Wins",
                    (contrast(k, ref, tests) for k, ref in pairs),
                ),
                table(
                    "Domain|" + columns,
                    ((label(d), *(number(rows[k]["domains"][d], 6) for k in cases)) for d in benchmark.DOMAINS),
                ),
                table(
                    "Task|" + columns,
                    (
                        (label(d) + " · " + label(t), *(number(rows[k]["tasks"][j], 6) for k in cases))
                        for j, (d, t) in enumerate(benchmark.TASKS)
                    ),
                ),
            ]
        )
        if refinement:
            parts.append(
                table(
                    "Task|Delay|" + columns,
                    (
                        (
                            label(d) + " · " + label(t),
                            f"{delay} ms",
                            *(number(rows[k]["task_margins"][j][a], 6) for k in cases),
                        )
                        for j, (d, t) in enumerate(benchmark.TASKS)
                        for a, delay in enumerate(archive.DELAYS)
                    ),
                )
            )
    return "\n\n".join(parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("evaluate", "replay"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refinement", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=coverage.FITS, default=coverage.FITS)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    unseen.environment()
    options = {"refinement": True} if args.refinement else {}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, suite in product(args.fits, SUITES):
            measure(pool, suite, i, resume=args.resume, replay=args.replay, **options)


if __name__ == "__main__":
    main()
