"""Paired uninterrupted controller visits, up to four times the longest supervised experience."""

import argparse
import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product

import numpy as np

from . import archive, capacity, cohort, statistics, streaming
from . import lifetime as study

WINDOWS = (32, 128, 250, 512, 2048, 4096, 8192)
LENGTH = WINDOWS[-1]
PRICE = 0.25
FIELDS = streaming.FIELDS
PRIMARY = ("s256", "s1024", "s4096", "varied")


def starts(i):
    first = 1230000 + cohort.LIVES * study.FITS.index(i)
    return list(range(first, first + cohort.LIVES))


def path(case, i):
    study.schedule(case, i)
    return study.ROOT / "visits" / f"{case}-{i}.npz"


def identity(case, i):
    return {
        "case": case,
        "fit": i,
        "starts": starts(i),
        "source": archive.digest(study.path(case, i)),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "windows": WINDOWS,
        "fields": FIELDS,
        "price": PRICE,
        "interval_ms": 80,
        "order": "little",
    }


class Trace:
    """One visit whose prefixes must reproduce short experiments exactly."""

    windows = WINDOWS

    def __init__(self):
        self.rows = []
        self.digest = hashlib.sha256()
        self.steps = 0

    def observe(self, step, first, second, reward, calls):
        if step != self.steps + 1:
            raise ValueError("Missing or repeated interval")
        self.steps = step
        for array in (first, second, reward, calls):
            self.digest.update(np.ascontiguousarray(array, dtype="<f8"))

    def save(self, step, scores):
        if self.steps != step or step != self.windows[len(self.rows)]:
            raise ValueError("Unexpected prefix length")
        self.rows.append(scores)


def visit(job, *, packed=False, device=False):
    net, body, seeds, _ = job
    if device:
        from .device_projection import for_visit

        with for_visit(net, body, seeds[0]) as tested:
            return _compare(job, tested)
    if packed:
        from .fast_projection import for_visit

        return _compare(job, for_visit(net, body, seeds[0]))
    return _compare(job, net)


def _compare(job, tested):
    net, body, seeds, delay = job
    trace = Trace()
    full, calls = streaming.rollout(tested, body, seeds, delay, price=PRICE, length=LENGTH, trace=trace)
    # Always check the prefix on the original NumPy implementation.
    short, early = streaming.rollout(net, body, seeds, delay, price=PRICE, length=250)
    if trace.steps != LENGTH or len(trace.rows) != len(WINDOWS) or not np.isin(calls, (1, 2)).all():
        raise ValueError("Unexpected length or call count")
    for a, b in ((short, trace.rows[WINDOWS.index(250)]), (early, calls[:250]), (full, trace.rows[-1])):
        np.testing.assert_array_equal(a, b)
    packed = np.packbits(calls == 2, axis=0, bitorder="little")
    return np.stack(trace.rows), packed, np.frombuffer(trace.digest.digest(), dtype=np.uint8)


def check(values, requests, fingerprints):
    shape = (len(archive.BODIES), len(archive.DELAYS))
    if (
        values.shape != (*shape, len(WINDOWS), cohort.LIVES, len(FIELDS))
        or not np.isfinite(values).all()
        or requests.shape != (*shape, LENGTH // 8, cohort.LIVES)
        or requests.dtype != np.uint8
        or fingerprints.shape != (*shape, 32)
        or fingerprints.dtype != np.uint8
        or not fingerprints.any(-1).all()
    ):
        raise ValueError("Unexpected long visit archive")
    if (
        (np.abs(values[..., :3]) > 1.000001).any()
        or (values[..., 3:] < 0).any()
        or (values[..., 3] % 1).any()
        or (np.diff(values[..., 3], axis=2) < 0).any()
        or (values[..., 4] > 1.000001).any()
        or (values[..., 6] > 1.000001).any()
        or (values[..., 7] > 2.000001).any()
    ):
        raise ValueError("Impossible long visit measurement")
    used = np.unpackbits(requests, axis=2, bitorder="little")
    for j, k in enumerate(WINDOWS):
        if not np.array_equal(values[:, :, j, :, 5], (1 + used[:, :, :k]).mean(2)):
            raise ValueError("Reading counts disagree with the packed schedule")
        # 'early' uses 250 physics ticks, i.e. the first five seconds, if available.
        if k >= 128 and not np.array_equal(values[:, :, j, :, 1], values[:, :, 1, :, 1]):
            raise ValueError("A prefix changed the initial score")
        if k // 2 in WINDOWS:
            before = values[:, :, WINDOWS.index(k // 2), :, 0]
            if not np.allclose((before + values[:, :, j, :, 2]) / 2, values[:, :, j, :, 0], rtol=0, atol=2e-11):
                raise ValueError("Second half does not match the recorded prefix")


def read(case, i):
    meta = identity(case, i)
    fields = ("values", "requests", "fingerprints")
    with np.load(path(case, i), allow_pickle=False) as data:
        if set(data) != {*meta, *fields} or any(not np.array_equal(data[k], v) for k, v in meta.items()):
            raise ValueError("Long visit, weights or starts changed")
        rows = tuple(data[k] for k in fields)
    check(*rows)
    return rows


def collect(pool, cases, i, *, resume, replay, packed=False, device=False):
    tasks = {}
    for case in cases:
        net = study.model(case, i)
        dest = path(case, i)
        if dest.exists() and not replay:
            if not resume:
                raise FileExistsError(dest)
            read(case, i)
            continue
        tasks[case] = (net, read(case, i) if replay else None)
    # Interleave arms with the most expensive body first to limit idle workers.
    order = sorted(archive.BODIES, key=lambda b: b != "quad")
    run = partial(visit, device=True) if device else partial(visit, packed=True) if packed else visit
    runs = {
        (b, d, k): pool.submit(run, (tasks[k][0], b, starts(i), d)) for b, d, k in product(order, archive.DELAYS, tasks)
    }
    for case, (_, previous) in tasks.items():
        rows = [runs[b, d, case].result() for b, d in product(archive.BODIES, archive.DELAYS)]
        results = [
            np.stack(col).reshape(len(archive.BODIES), len(archive.DELAYS), *col[0].shape)
            for col in zip(*rows, strict=True)
        ]
        check(*results)
        if replay:
            for a, b in zip(results, previous, strict=True):
                np.testing.assert_array_equal(a, b)
        else:
            archive.output(
                path(case, i), values=results[0], requests=results[1], fingerprints=results[2], **identity(case, i)
            )
            read(case, i)
        print("Replayed" if replay else "Measured", "lifetime", case, i, flush=True)


def validate():
    inventory = {path(k, i) for k, i in product(study.ALL, study.FITS)}
    inventory.update(study.path(k, i) for k, i in product(study.ALL_TRAIN, study.FITS))
    if set(study.ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Missing or unexpected lifetime models or visits")
    for k, i in product(study.ALL, study.FITS):
        study.model(k, i)
        read(k, i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def describe(values):
    """Keep fit-level scores. Ticks and repeated measurements are not independent samples."""
    expected = (len(study.FITS), len(archive.BODIES), len(archive.DELAYS), len(WINDOWS), cohort.LIVES, len(FIELDS))
    if values.shape != expected or not np.isfinite(values).all():
        raise ValueError("Expected complete paired long visits")
    # Shape after averaging the two delays and eight starts: fit, body, window, field.
    body = values.mean((2, 4))
    primary = body[:, statistics.MAIN].mean(1)
    extra = body[:, statistics.EXTRA].mean(1)
    short = WINDOWS.index(250)

    def group(a):
        return {
            "reward": a[..., 0].mean(0).tolist(),
            "calls": (a[..., 5].mean(0) - 1).tolist(),
            "late": float(a[:, -1, 2].mean()),
            "late_calls": float(2 * a[:, -1, 5].mean() - a[:, -2, 5].mean() - 1),
            "crashes": a[..., 3].mean(0).tolist(),
            "per_minute": float(60 * a[:, -1, 3].mean() / (LENGTH * 0.08)),
            "blocks": a[:, -1, 0].tolist(),
            "blocks_20": a[:, short, 0].tolist(),
            "blocks_late": a[:, -1, 2].tolist(),
            "motors": float(a[:, -1, 4].mean()),
            "revision": float(a[:, -1, 7].mean()),
        }

    return {
        "main": group(primary),
        "extra": group(extra),
        "body": {b: group(body[:, j]) for j, b in enumerate(archive.BODIES)},
        "delays": values[:, statistics.MAIN, :, -1, :, 0].mean((0, 1, 3)).tolist(),
    }


def comparisons(rows):
    def scores(k, group="main", field="blocks"):
        return np.asarray(rows[k][group][field])

    def contrast(group, field):
        return capacity._family({k: scores(k, group, field) - scores("s64", group, field) for k in PRIMARY})

    def secondary(changes):
        return {
            k: {name: v for name, v in t.items() if name not in ("p", "adjusted", "passed")} for k, t in changes.items()
        }

    return {
        "primary": contrast("main", "blocks"),
        "twenty": secondary(contrast("main", "blocks_20")),
        "late": secondary(contrast("main", "blocks_late")),
        "extra": secondary(contrast("extra", "blocks")),
        **{
            original: secondary(capacity._family({k: scores(k) - scores(original) for k in study.TRAIN}))
            for original in study.ORIGINAL
        },
    }


def records(cases):
    import json

    rows = {}
    for k in cases:
        rows[k] = describe(np.stack([read(k, i)[0] for i in study.FITS]))
        if k in study.ALL_TRAIN:
            histories = []
            for i in study.FITS:
                with np.load(study.path(k, i), allow_pickle=False) as data:
                    histories.append(json.loads(str(data["meta"]))["history"])
            h = np.array(histories)
            rows[k]["clip"] = {
                "frequency": float(h[..., 7].mean()),
                "multiplier": float(h[..., 8].mean()),
                "last_reward": float(h[:, -1, 1].mean()),
                "last_call": float(h[:, -1, 5].mean()),
            }
    return rows


def summary():
    rows = records(study.CASES)
    return {
        "seconds": [n * 0.08 for n in WINDOWS],
        "fits": study.FITS,
        "starts": [starts(i) for i in study.FITS],
        "records": rows,
        "tests": comparisons(rows),
    }


def results(data, transfer):
    from .tables import estimate, number, table

    rows, tests = data["records"], data["tests"]
    labels = study.LABELS

    def durations(k, metric):
        return [labels[k], *(number(a, 5) for a in rows[k]["main"][metric])]

    def head(k):
        r = tests["primary"][k]
        return [
            labels[k],
            estimate(r, 5),
            r["positive"],
            r["negative"],
            number(r["adjusted"], 6),
            "Yes" if r["passed"] else "No",
        ]

    def pool(k):
        r = rows[k]
        return [
            labels[k],
            number(r["main"]["late"]),
            number(r["extra"]["reward"][-1]),
            *(number(a) for a in r["delays"]),
            number(r["main"]["per_minute"], 3),
            number(r["main"]["late_calls"]),
        ]

    def terminal(k, b):
        r = rows[k]["body"][b]
        return [
            labels[k],
            number(r["reward"][2]),
            number(r["reward"][-1]),
            number(r["late"]),
            number(r["crashes"][2], 3),
            number(r["crashes"][-1], 3),
            number(r["calls"][-1]),
        ]

    def last(k):
        clip = rows[k]["clip"]
        return [labels[k], *(number(clip[m], 5) for m in ("frequency", "multiplier", "last_reward", "last_call"))]

    header = "Practice|" + "|".join(f"{n:g} s" for n in data["seconds"])
    passed = [labels[k] for k, r in tests["primary"].items() if r["passed"]]
    answer = (
        ("Practice schedules that passed the primary comparison with 2.56 seconds include " + ", ".join(passed) + ".")
        if passed
        else "No practice schedule passed the primary comparison with 2.56 seconds."
    )
    parts = [
        "# How long should one experience last?",
        "[Design fixed before fitting](lifetime-design.md) · [Shorter study and gradient credit](exposure.md) · [Reproduction](reproduce.md)",
        answer
        + " Each frozen controller ran for 655.36 seconds on each start. The longest training experience lasted 163.84 seconds. Every 20-second prefix matched a separate visit exactly.",
        "## Mean reward through each point in the visit",
        "Each column averages from time zero across seven bodies, two delays, eight starts and eight paired fits. Longer and Wider + longer are untouched controls. The five rows below them begin from the same Wider + longer parent in each block.",
        table(header, [durations(k, "reward") for k in study.CASES]),
        "## Primary comparison",
        "Each row subtracts the short continuation within each run. Intervals use 20,000 paired bootstrap resamples. The sign tests share one Holm correction across these four comparisons.",
        table("Practice|Mean difference [95% interval]|Wins|Losses|Adjusted p|Passed", [head(k) for k in PRIMARY]),
        "## Secondary diagnostics",
        "These estimates describe the trade-offs. They do not qualify a production checkpoint.",
        table(
            "Practice|First 20 s vs short|Last 327.68 s vs short|Additional bodies vs short",
            [[labels[k], *(estimate(tests[m][k]) for m in ("twenty", "late", "extra"))] for k in PRIMARY],
        ),
        table(
            "Practice|Full vs Wider + longer|Full vs Longer",
            [[labels[k], estimate(tests["expanded"][k]), estimate(tests["longer"][k])] for k in study.TRAIN],
        ),
        table(
            "Practice|Last 327.68 s|Additional bodies|0 ms|40 ms|Crashes/min|Late request rate",
            [pool(k) for k in study.CASES],
        ),
        "## Fraction of optional calls taken through each point",
        table(header, [durations(k, "calls") for k in study.CASES]),
        "## Transfer to independent physics",
        "Frozen weights, native eight-second rewards, equal weight per task. The domain averages give equal weight to each domain instead. The extra columns make this comparable with other transfer tests.",
        table(
            "Practice|14 tasks|By domain|6 large tasks|By domain",
            [
                [
                    labels[k],
                    *(
                        number(transfer[s]["records"][k][f], 5)
                        for s in ("standard", "large")
                        for f in ("mean", "equal_domains")
                    ),
                ]
                for k in study.CASES
            ],
        ),
        "## Training measurements",
        "Clipping is the fraction of optimizer steps that crossed the global norm limit. The multiplier is applied to parameter gradients before AdamW. The last two columns describe the final twelve updates in the generated training worlds.",
        table("Practice|Clipping|Mean multiplier|Final training reward|Final requests", [last(k) for k in study.TRAIN]),
        "## Native results by body",
        "Crashes are cumulative events per visit. Bodies differ in what counts as a failure. The first seven are the primary comparison. The other four test transfer.",
    ]
    for b in archive.BODIES:
        parts.extend(
            [
                "### " + b.replace("_", " ").title(),
                table(
                    "Practice|20 s|655.36 s|Last half|Crashes at 20 s|Crashes at end|Requests",
                    [terminal(k, b) for k in study.CASES],
                ),
            ]
        )
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("evaluate", "replay"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--resume", action="store_true")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--packed-projection", action="store_true", help="Opt into the locally checked wide CPU projection"
    )
    backend.add_argument(
        "--device-projection",
        action="store_true",
        help="Use a checked GPU for the largest layout and packed CPU elsewhere",
    )
    parser.add_argument("--fits", nargs="+", type=int, choices=study.FITS, default=study.FITS)
    parser.add_argument("--cases", nargs="+", choices=study.ALL, default=study.ALL)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1 or any(len(a) != len(set(a)) for a in (args.fits, args.cases)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and cases, and --resume only with --evaluate")
    # Do not inherit a CUDA context, even when invoked from an already active process.
    context = multiprocessing.get_context("spawn") if args.device_projection else None
    with ProcessPoolExecutor(args.jobs, mp_context=context) as pool:
        for i in args.fits:
            collect(
                pool,
                args.cases,
                i,
                resume=args.resume,
                replay=args.replay,
                packed=args.packed_projection,
                device=args.device_projection,
            )


if __name__ == "__main__":
    main()
