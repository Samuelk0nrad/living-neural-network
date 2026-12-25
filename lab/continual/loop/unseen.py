"""Transfer to every remaining clock-compatible Control Suite benchmark, with frozen weights."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

from . import archive, cohort, external, statistics

ROOT = cohort.FOLDER / "unseen"
# Number of sensor wires, motor wires and native steps in one 40 ms packet.
INTERFACES = {
    ("cheetah", "run"): (17, 6, 4),
    ("fish", "upright"): (21, 5, 1),
    ("fish", "swim"): (24, 5, 1),
    ("hopper", "stand"): (15, 4, 2),
    ("hopper", "hop"): (15, 4, 2),
    ("manipulator", "bring_ball"): (44, 5, 4),
}
TASKS = tuple(INTERFACES)
DOMAINS = tuple(dict.fromkeys(d for d, _ in TASKS))
BASELINES = ("idle", "random")
EXTRA = ("affine", "sparse", "varied")
CASES = (*BASELINES, "direct", "physics", "equal", "visible", "changing", "mixed", *EXTRA)
PAIRS = (
    ("physics", "direct"),
    ("equal", "direct"),
    ("changing", "visible"),
    ("mixed", "visible"),
    *((key, "mixed") for key in EXTRA),
    *((key, control) for key in CASES for control in BASELINES if key != control),
)


def cases():
    return dict.fromkeys(CASES, cohort.FITS)


def starts(i):
    first = 860000 + cohort.LIVES * cohort.FITS.index(i)
    return tuple(range(first, first + cohort.LIVES))


def path(case, i):
    if case not in CASES or i not in cohort.FITS:
        raise ValueError("Unregistered transfer trial")
    return ROOT / "trials" / f"{case}-{i}.npz"


@lru_cache(maxsize=24)
def source(case, i):
    if case not in CASES or i not in cohort.FITS:
        raise ValueError("Unregistered transfer model")
    if case in EXTRA:
        from . import response_learning

        return response_learning.source(case, i)
    return external.source(case, i)


def environment():
    """Rebuild the complement of the original suite from clocks alone, before any scoring."""
    from dm_control import suite

    external.environment()
    remaining = {}
    for key in suite.BENCHMARKING:
        if key in external.TASKS:
            continue
        env = suite.load(*key, task_kwargs={"random": 32})
        try:
            repeat = external.duration(env)
            if repeat is not None:
                n = sum(int(np.prod(s.shape)) for s in env.observation_spec().values())
                remaining[key] = (n, env.action_spec().shape[0], repeat)
        finally:
            env.close()
    if remaining != INTERFACES or external.WINDOWS != 100:
        raise ValueError("Changed set of clock-compatible benchmarks, interfaces or duration")


def identity(case, i):
    return {
        "case": case,
        "block": i,
        "source": source(case, i)[1],
        "version": tuple(external.VERSIONS.items()),
        "seeds": starts(i),
        "tasks": TASKS,
        "interfaces": tuple(INTERFACES.values()),
        "delays": archive.DELAYS,
        "windows": external.WINDOWS,
        "clock_ms": 40,
        "fields": external.COLUMNS,
        "tapes": external.TAPES,
    }


def check(case, i, rows):
    meta = identity(case, i)
    if set(rows) != set(meta) | {"initial", "actions", "values"} or any(
        not np.array_equal(rows[k], value) for k, value in meta.items()
    ):
        raise ValueError("Different tasks, controller, clock or initial draws")
    shape = (len(TASKS), len(archive.DELAYS), cohort.LIVES)
    values = rows["values"]
    if values.shape != (*shape, len(external.COLUMNS)) or not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite visits")
    mean, late, power, peak = np.moveaxis(values, -1, 0)
    early = 2 * mean - late
    if (
        values.min() < -1e-8
        or values.max() > 1 + 1e-8
        or early.min() < -1e-8
        or np.any(peak + 1e-12 < np.maximum(early, late))
    ):
        raise ValueError("Inconsistent rewards or motor power")
    for field in ("initial", "actions"):
        a = rows[field]
        if a.shape != shape or a.dtype.kind != "U" or not np.all(np.char.str_len(a) == 64):
            raise ValueError("Missing visit fingerprints")
        # A digest includes every dimension and all values in the command and reward tapes.
        if set("".join(a.ravel())) - set("0123456789abcdef"):
            raise ValueError("Invalid visit fingerprints")
    if not np.array_equal(rows["initial"][:, 0], rows["initial"][:, 1]):
        raise ValueError("Motor lag changed the initial world or wiring")
    if case == "idle" and (
        np.any(power)
        or not np.array_equal(rows["actions"][:, 0], rows["actions"][:, 1])
        or not np.array_equal(values[:, 0], values[:, 1])
    ):
        raise ValueError("Zero-command trials changed under motor delay")


def read(case, i):
    with np.load(path(case, i), allow_pickle=False) as data:
        rows = dict(data)
    check(case, i, rows)
    return rows


def _visit(args):
    case, i, task, delay = args
    net = source(case, i)[0]
    return tuple(zip(*(external.episode(task, s, delay, case, net) for s in starts(i)), strict=True))


def measure(pool, case, i, *, resume, replay):
    target = path(case, i)
    if target.exists() and not resume and not replay:
        raise FileExistsError(target)
    existing = read(case, i) if replay or target.exists() else None
    if resume and existing is not None and not replay:
        data = existing
    else:
        data = identity(case, i)
        visits = pool.map(_visit, product([case], [i], TASKS, archive.DELAYS))
        for field, groups in zip(("values", "initial", "actions"), zip(*visits, strict=True), strict=True):
            a = np.asarray(groups)
            data[field] = a.reshape(len(TASKS), len(archive.DELAYS), *a.shape[1:])
        check(case, i, data)
    # Subset runs may start with any method. Pair with the first saved reference.
    for other in CASES:
        if other != case and path(other, i).is_file():
            np.testing.assert_array_equal(read(other, i)["initial"], data["initial"])
            break
    if replay:
        external.compare(existing, data)
    elif existing is None:
        archive.output(target, **data)
    else:
        return
    print("Replayed" if replay else "Measured", case, i, flush=True)


def _paired():
    for i in cohort.FITS:
        reference = None
        for case in CASES:
            rows = read(case, i)
            if reference is None:
                reference = rows["initial"]
            if not np.array_equal(reference, rows["initial"]):
                raise ValueError("Starting conditions or anonymous wires changed across methods")
            yield case, i, rows["values"]


def validate():
    inventory = {path(case, i) for case, i, _ in _paired()}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Unexpected held-out archive inventory")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(a):
    """Average tasks within domain before averaging domains. Keep visit means and task sums distinct."""
    shape = (len(cohort.FITS), len(TASKS), len(archive.DELAYS), cohort.LIVES, len(external.COLUMNS))
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Expected complete paired task scores")
    domain = np.stack([a[:, [j for j, (d, _) in enumerate(TASKS) if d == name]].mean(1) for name in DOMAINS], axis=1)
    tasks = a[..., 0].mean((0, 2, 3))
    total = tasks * (2 * external.WINDOWS)
    native = total * np.array([steps for _, _, steps in INTERFACES.values()])
    return {
        "mean": float(domain[..., 0].mean()),
        "equal_tasks": float(tasks.mean()),
        "blocks": domain[..., 0].mean((1, 2, 3)).tolist(),
        "margins": domain[..., 0].mean((0, 1, 3)).tolist(),
        "early": float((2 * domain[..., 0] - domain[..., 1]).mean()),
        "late": float(domain[..., 1].mean()),
        "effort": float(domain[..., 2].mean()),
        "domains": dict(zip(DOMAINS, domain[..., 0].mean((0, 2, 3)).tolist(), strict=True)),
        "tasks": tasks.tolist(),
        "positive": (a[..., 3] > 0).mean((0, 2, 3)).tolist(),
        "totals": total.tolist(),
        "native_totals": native.tolist(),
    }


def summary():
    rows = {k: [] for k in CASES}
    for case, _, values in _paired():
        rows[case].append(values)
    records = {k: summarize(np.stack(v)) for k, v in rows.items()}
    for record in records.values():
        for field in ("tasks", "totals", "native_totals"):
            record[field + "_over_idle"] = (np.array(record[field]) - records["idle"][field]).tolist()
    tests = {}
    for a, b in PAIRS:
        effect = statistics.effect(records[a]["blocks"], records[b]["blocks"])
        tests[a + "-" + b] = {k: v for k, v in effect.items() if k != "p"}
    return {
        "records": records,
        "tests": tests,
        "tasks": TASKS,
        "domains": DOMAINS,
        "versions": external.VERSIONS,
        "interfaces": tuple(INTERFACES.values()),
    }


def results(study):
    """Render the portable record without importing the simulator or loading a checkpoint."""
    from .tables import estimate, label, number, table

    rows, tasks, domains = study["records"], study["tasks"], study["domains"]
    titles = [label(d) + " · " + label(t) for d, t in tasks]
    parts = [
        "# Transfer to six held-out tasks with larger bodies",
        "[Protocol and task selection](unseen-design.md) · [Earlier simulator comparison](external.md)",
        (
            "Every controller faces the same six tasks, eight seconds per visit, 96 paired starts per task and both motor delays. "
            "The primary score weights each of four domains equally. The score for each task is its native mean reward. "
            "These tests use simulated bodies. They do not measure performance on physical robots."
        ),
        "## Matched performance by controller",
        table(
            "Method|Equal domains|Equal tasks|0 ms|40 ms|First half|Last half|Motor power",
            (
                (
                    label(k),
                    *(
                        number(x, 6)
                        for x in (r["mean"], r["equal_tasks"], *r["margins"], r["early"], r["late"], r["effort"])
                    ),
                )
                for k, r in rows.items()
            ),
        ),
        table(
            "Method|" + "|".join(label(d) for d in domains),
            ((label(k), *(number(r["domains"][d], 6) for d in domains)) for k, r in rows.items()),
        ),
        "## Paired differences",
        (
            "Each interval resamples 12 complete paired blocks. The last column counts blocks with a positive difference. "
            "The contrasts are descriptive. No controller qualifies for deployment from these data."
        ),
        table(
            "Comparison|Mean difference [95% interval]|Improved blocks",
            (
                (" − ".join(label(name) for name in key.split("-")), estimate(v, 6), f"{v['positive']} / 12")
                for key, v in study["tests"].items()
            ),
        ),
        "## Per-task rewards and first contact",
        (
            "Any reward is the fraction of visits with a positive 40 ms reward at least once. Tiny positive rewards count. "
            "The packet total sums the 200 interval averages in a visit. The native total sums all simulator steps in the same visit. "
            "Both columns show averages across visits. Native step counts vary between tasks, so compare totals within a task."
        ),
        table(
            "Task|Method|Mean|Over idle|Any reward|Packet total|Over idle|Native total|Over idle",
            (
                (
                    title,
                    label(k),
                    number(r["tasks"][j], 6),
                    number(r["tasks_over_idle"][j], 6),
                    f"{r['positive'][j]:.2%}",
                    *(
                        number(r[field][j], 5)
                        for field in ("totals", "totals_over_idle", "native_totals", "native_totals_over_idle")
                    ),
                )
                for j, title in enumerate(titles)
                for k, r in rows.items()
            ),
        ),
    ]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for key in ("evaluate", "replay"):
        mode.add_argument("--" + key, action="store_true")
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS)
    p.add_argument("--cases", nargs="+", choices=CASES)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    environment()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for case in args.cases or CASES:
            for i in args.fits or cohort.FITS:
                measure(pool, case, i, resume=args.resume, replay=args.replay)
