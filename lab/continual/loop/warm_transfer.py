"""Transfer the six final warm-up controllers to both MuJoCo suites with frozen weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

from . import archive, cohort, external, paired_transfer, statistics, unseen, warmup

ROOT = cohort.FOLDER / "warm-transfer"
SUITES = {"standard": (external, 1160000), "large": (unseen, 1161000)}
CASES = warmup.CASES
PAIRS = (
    ("freeze", "joint"),
    ("ramp", "joint"),
    ("joint", "sequential"),
    ("rehearse", "joint_rehearse"),
    ("joint_rehearse", "joint"),
    ("rehearse", "freeze"),
    ("rehearse", "joint"),
)
COMPARISONS = (*("-".join(pair) for pair in PAIRS), "interaction")


def starts(suite, i):
    first = SUITES[suite][1] + cohort.LIVES * warmup.FITS.index(i)
    return tuple(range(first, first + cohort.LIVES))


def path(suite, i):
    if suite not in SUITES or i not in warmup.FITS:
        raise ValueError("Unknown warm-up transfer trial")
    return ROOT / f"{suite}-{i}.npz"


def identity(suite, i):
    return paired_transfer.metadata(
        suite, i, CASES, [warmup.path(k, i, "online") for k in CASES], starts(suite, i), SUITES[suite][0].TASKS
    )


def _shape(suite):
    return len(CASES), len(SUITES[suite][0].TASKS), len(archive.DELAYS), cohort.LIVES


def check(suite, i, data):
    paired_transfer.check(identity(suite, i), data)


def read(suite, i):
    return paired_transfer.read(path(suite, i), identity(suite, i))


@lru_cache(maxsize=len(CASES))
def _network(case, i, digest):
    net = warmup.model(case, i, "online")
    if net.count != 101640 or archive.digest(warmup.path(case, i, "online")) != digest:
        raise ValueError("Different final warm-up checkpoint during transfer")
    return net


def _visit(args):
    i, (case, digest), task, delay, seeds = args
    net = _network(case, i, digest)
    return tuple(zip(*(external.episode(task, s, delay, case, net) for s in seeds), strict=True))


def measure(pool, suite, i, *, resume, replay):
    paired_transfer.measure(pool, path(suite, i), identity(suite, i), _visit, resume=resume, replay=replay)


def validate():
    files = {path(suite, i) for suite, i in product(SUITES, warmup.FITS)}
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Unexpected warm-up transfer archive inventory")
    for suite, i in product(SUITES, warmup.FITS):
        read(suite, i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def _differences(scores):
    changes = {a + "-" + b: scores[a] - scores[b] for a, b in PAIRS}
    changes["interaction"] = changes["rehearse-freeze"] - changes["joint_rehearse-joint"]
    return changes


def summarize(suite, values):
    benchmark = SUITES[suite][0]
    shape = (len(warmup.FITS), *_shape(suite), len(external.COLUMNS))
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError("Expected complete warm-up transfer blocks")
    rows = {case: benchmark.summarize(values[:, j]) for j, case in enumerate(CASES)}
    domains = tuple(benchmark.DOMAINS)
    blocks = _differences({k: np.asarray(row["blocks"]) for k, row in rows.items()})
    tasks = _differences({k: np.asarray(row["tasks"]) for k, row in rows.items()})
    by_domain = _differences({k: np.array([row["domains"][d] for d in domains]) for k, row in rows.items()})
    tests = {}
    for key, delta in blocks.items():
        # Form all four terms of the interaction inside a block before resampling.
        effect = statistics.effect(delta, np.zeros_like(delta))
        del effect["p"]
        gains = by_domain[key]
        remaining = (gains.sum() - gains) / (len(domains) - 1)
        tests[key] = {
            **effect,
            "tasks": tasks[key].tolist(),
            "domains": dict(zip(domains, gains.tolist(), strict=True)),
            "omit": dict(zip(domains, remaining.tolist(), strict=True)),
        }
    return {"tasks": benchmark.TASKS, "domains": domains, "records": rows, "tests": tests}


def summary():
    return {suite: summarize(suite, np.stack([read(suite, i)["values"] for i in warmup.FITS])) for suite in SUITES}


def results(study):
    """Render the portable record without starting the simulator."""
    from .tables import estimate, label, number, table

    def row(case, r):
        values = (r["mean"], r["equal_tasks"], *r["margins"], r["early"], r["late"], r["effort"])
        return (warmup.LABELS[case], *(number(v, 6) for v in values))

    def positive(values):
        return f"{sum(x > 0 for x in values)} / {len(values)}"

    def comparison(key, test):
        name = "Interaction" if key == "interaction" else " − ".join(warmup.LABELS[k] for k in key.split("-"))
        omit = test["omit"].values()
        return (
            name,
            estimate(test, 6),
            positive(test["blocks"]),
            positive(test["domains"].values()),
            positive(test["tasks"]),
            f"{min(omit):.6f} to {max(omit):.6f}",
        )

    parts = [
        "# Does a motor warm-up transfer to a second simulator?",
        "[Protocol](warm-transfer-design.md) · [Project bodies](warmup.md) · [Overview](README.md)",
        (
            "Each controller used its final weights after 3,072 online updates. Each task had 96 paired starts "
            "at each motor delay. We averaged eight seconds of native reward and gave each domain equal weight "
            "within its suite. All differences are descriptive. The 95% intervals resample twelve paired blocks."
        ),
        (
            "The interaction subtracts the effect of rehearsal after immediate joint training from its effect "
            "after motor warm-up. It can be positive even if rehearsal hurts both. Positive counts show the "
            "breadth of each gain. The last column gives the range of gains when we omit one domain at a time."
        ),
        (
            "A single task can drive a domain average. Staying still can earn balance reward, and nearly zero "
            "means can hide occasional sparse rewards. These familiar simulated tasks provide no test on hardware."
        ),
    ]
    for key, title in (("standard", "Fourteen original tasks"), ("large", "Six tasks with larger bodies")):
        rows, tests, domains, tasks = (study[key][k] for k in ("records", "tests", "domains", "tasks"))
        if set(rows) != set(CASES) or set(tests) != set(COMPARISONS):
            raise ValueError("Different controller set or comparisons in warm-up transfer report")
        columns = "|".join(warmup.LABELS[k] for k in CASES)
        parts.extend(
            [
                "## " + title,
                table(
                    "Method|Equal domains|Equal tasks|0 ms|40 ms|First half|Last half|Motor power",
                    (row(k, rows[k]) for k in CASES),
                ),
                table(
                    "Comparison|Mean difference [95% interval]|Positive blocks|Domains up|Tasks up|Omit one domain",
                    (comparison(k, tests[k]) for k in COMPARISONS),
                ),
                table(
                    "Domain|" + columns,
                    ((label(d), *(number(rows[k]["domains"][d], 6) for k in CASES)) for d in domains),
                ),
                table(
                    "Task|" + columns,
                    (
                        (label(d) + " · " + label(t), *(number(rows[k]["tasks"][j], 6) for k in CASES))
                        for j, (d, t) in enumerate(tasks)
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
    parser.add_argument("--fits", nargs="+", type=int, choices=warmup.FITS, default=warmup.FITS)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args(argv)
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    unseen.environment()
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for i, suite in product(args.fits, SUITES):
            measure(executor, suite, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
