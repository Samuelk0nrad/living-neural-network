"""Transfer of the duration and goal treatments to two previously studied simulator suites."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import product

import numpy as np

from . import archive, cohort, duration, external, statistics, unseen

ROOT = cohort.FOLDER / "duration-transfer"
FREQUENCY_ROOT = cohort.FOLDER / "frequency-transfer"
FREQUENCY_STARTS = {"standard": 1110000, "large": 1111000}
SUITES = {"standard": (external, 1080000), "large": (unseen, 1081000)}
CASES = duration.LEARNED


def _pairs(plan):
    a, b = plan.high, plan.low
    return (
        ("long_" + a, "short_" + a),
        ("long_" + a, "long_" + b),
        ("long_" + a, "long"),
        ("short_" + a, "short_" + b),
        ("long", "short"),
        ("long_" + b, "short_" + b),
    )


PAIRS = _pairs(duration.ORIGINAL)
FREQUENCY_PAIRS = _pairs(duration.FOLLOWUP)


def starts(suite, i, *, frequency=False):
    base = FREQUENCY_STARTS[suite] if frequency else SUITES[suite][1]
    first = base + cohort.LIVES * duration.FITS.index(i)
    return tuple(range(first, first + cohort.LIVES))


def path(suite, i, *, frequency=False):
    if suite not in SUITES or i not in duration.FITS:
        raise ValueError("Unknown duration transfer trial")
    return (FREQUENCY_ROOT if frequency else ROOT) / f"{suite}-{i}.npz"


def identity(suite, i, *, frequency=False):
    cases = duration.FREQUENCY if frequency else CASES
    return {
        "suite": suite,
        "cases": cases,
        "sources": tuple(archive.digest(duration.path(case, i)) for case in cases),
        "block": i,
        "seeds": starts(suite, i, frequency=frequency),
        "tasks": SUITES[suite][0].TASKS,
        "delays": archive.DELAYS,
        "windows": external.WINDOWS,
        "clock_ms": 40,
        "fields": external.COLUMNS,
        "version": tuple(external.VERSIONS.items()),
        "tapes": external.TAPES,
        **({"interfaces": tuple(unseen.INTERFACES.values())} if suite == "large" else {}),
    }


def check(suite, i, data, *, frequency=False):
    meta = identity(suite, i, frequency=frequency)
    if set(data) != set(meta) | {"initial", "actions", "values"} or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in meta.items()
    ):
        raise ValueError("Different duration files, starting draws or simulator")
    shape = (len(meta["cases"]), len(meta["tasks"]), len(archive.DELAYS), cohort.LIVES)
    v = data["values"]
    if v.dtype != np.float64 or v.shape != (*shape, len(external.COLUMNS)) or not np.isfinite(v).all():
        raise ValueError("Missing or nonfinite visits")
    mean, late, _, peak = np.moveaxis(v, -1, 0)
    early = 2 * mean - late
    if v.min() < -1e-8 or v.max() > 1 + 1e-8 or early.min() < -1e-8 or np.any(peak + 1e-12 < np.maximum(early, late)):
        raise ValueError("Inconsistent rewards or motor effort")
    for k in ("initial", "actions"):
        a = data[k]
        if (
            a.shape != shape
            or a.dtype != np.dtype("U64")
            or not np.all(np.char.str_len(a) == 64)
            or set("".join(a.ravel())) - set("0123456789abcdef")
        ):
            raise ValueError("Invalid visit fingerprints")
    # Compare each task and seed with the same task and seed in the first arm at zero delay.
    if not np.all(data["initial"] == data["initial"][:1, :, :1]):
        raise ValueError("Initial state or anonymous wires changed across methods or delays")


def read(suite, i, *, frequency=False):
    with np.load(path(suite, i, frequency=frequency), allow_pickle=False) as saved:
        data = dict(saved)
    check(suite, i, data, frequency=frequency)
    return data


@lru_cache(maxsize=6)
def _network(case, i, digest):
    net = duration.model(case, i)
    if net.count != 101640 or archive.digest(duration.path(case, i)) != digest:
        raise ValueError("Different duration checkpoint during transfer")
    return net


def _visit(args, *, frequency=False):
    suite, i, (case, digest), task, delay = args
    net = _network(case, i, digest)
    seeds = starts(suite, i, frequency=frequency)
    return tuple(zip(*(external.episode(task, s, delay, case, net) for s in seeds), strict=True))


def measure(pool, suite, i, *, resume, replay, frequency=False):
    target = path(suite, i, frequency=frequency)
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        read(suite, i, frequency=frequency)
        return
    original = read(suite, i, frequency=frequency) if replay else None
    data = identity(suite, i, frequency=frequency)
    files = zip(data["cases"], data["sources"], strict=True)
    jobs = product([suite], [i], files, data["tasks"], archive.DELAYS)
    visits = pool.map(partial(_visit, frequency=frequency), jobs)
    for k, groups in zip(("values", "initial", "actions"), zip(*visits, strict=True), strict=True):
        a = np.asarray(groups)
        data[k] = a.reshape(len(data["cases"]), len(data["tasks"]), len(archive.DELAYS), *a.shape[1:])
    check(suite, i, data, frequency=frequency)
    if replay:
        external.compare(original, data)
    else:
        archive.output(target, **data)
    name = "frequency transfer" if frequency else "duration transfer"
    print("Replayed" if replay else "Measured", name, suite, i, flush=True)


def validate(*, frequency=False):
    root = FREQUENCY_ROOT if frequency else ROOT
    files = set()
    for suite, i in product(SUITES, duration.FITS):
        read(suite, i, frequency=frequency)
        files.add(path(suite, i, frequency=frequency))
    if files != set(root.rglob("*.npz")):
        raise ValueError("Unexpected duration transfer archive inventory")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def summarize(suite, values, *, frequency=False):
    benchmark = SUITES[suite][0]
    plan = duration.FOLLOWUP if frequency else duration.ORIGINAL
    cases = plan.learned
    pairs = FREQUENCY_PAIRS if frequency else PAIRS
    shape = (
        len(duration.FITS),
        len(cases),
        len(benchmark.TASKS),
        len(archive.DELAYS),
        cohort.LIVES,
        len(external.COLUMNS),
    )
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError("Expected complete duration transfer blocks")
    rows = {k: benchmark.summarize(values[:, j]) for j, k in enumerate(cases)}
    scores = {k: np.asarray(v["blocks"]) for k, v in rows.items()}
    tests = {a + "-" + b: statistics.effect(scores[a], scores[b]) for a, b in pairs}

    def change(parent):
        return scores[parent + "_" + plan.high] - scores[parent + "_" + plan.low]

    tests["interaction"] = statistics.effect(change("long"), change("short"))
    return {
        "tasks": benchmark.TASKS,
        "domains": tuple(benchmark.DOMAINS),
        "records": rows,
        "tests": {k: {field: value for field, value in row.items() if field != "p"} for k, row in tests.items()},
    }


def summary(*, frequency=False):
    report = {}
    for key in SUITES:
        blocks = [read(key, i, frequency=frequency)["values"] for i in duration.FITS]
        report[key] = summarize(key, np.stack(blocks), frequency=frequency)
    return report


def results(study, *, frequency=False):
    from .tables import estimate, label, number, table

    def row(k, r):
        values = (r["mean"], r["equal_tasks"], *r["margins"], r["early"], r["late"], r["effort"])
        return (label(k), *(number(v, 6) for v in values))

    plan = duration.FOLLOWUP if frequency else duration.ORIGINAL
    experiment = plan.name
    contrast = f"{plan.high.capitalize()} advantage over {plan.low.capitalize()}"
    title = (
        "# Transferring frequent goal changes to a second simulator"
        if frequency
        else "# Transferring a longer training history to a second simulator"
    )
    parts = [
        title,
        f"[Protocol]({experiment}-transfer-design.md) · [Project bodies]({experiment}.md) · [Overview](README.md)",
        (
            "We kept the same controller weights across both suites. Each task had 96 paired starts at each delay. "
            "Scores average the native reward over eight seconds and weight each domain equally within its suite. "
            f"Intervals resample twelve training blocks. The interaction subtracts the {contrast} "
            "after short training from the same advantage after long training. All differences are descriptive."
        ),
    ]
    for key, title in (("standard", "Fourteen original tasks"), ("large", "Six tasks with larger bodies")):
        rows, tests, domains = (study[key][k] for k in ("records", "tests", "domains"))
        if set(rows) != set(plan.learned):
            raise ValueError(f"Different controller set in {experiment} transfer report")
        parts.extend(
            [
                "## " + title,
                table(
                    "Method|Equal domains|Equal tasks|0 ms|40 ms|First half|Last half|Motor power",
                    (row(k, r) for k, r in rows.items()),
                ),
                table(
                    "Comparison|Mean difference [95% interval]|Improved blocks",
                    (
                        (" − ".join(label(name) for name in k.split("-")), estimate(v, 6), f"{v['positive']} / 12")
                        for k, v in tests.items()
                    ),
                ),
                table(
                    "Method|" + "|".join(label(d) for d in domains),
                    ((label(k), *(number(r["domains"][d], 6) for d in domains)) for k, r in rows.items()),
                ),
            ]
        )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("evaluate", "replay"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--frequency", action="store_true", help="Use the separate 20%% versus 60%% goal-change study.")
    parser.add_argument("--fits", nargs="+", type=int, choices=duration.FITS, default=duration.FITS)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    unseen.environment()
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for fit, key in product(args.fits, SUITES):
            measure(executor, key, fit, resume=args.resume, replay=args.replay, frequency=args.frequency)
