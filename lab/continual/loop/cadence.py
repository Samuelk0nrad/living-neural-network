"""Does asking for readings change the effect of network width? Fixed weights throughout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product

import numpy as np

from . import archive, capacity, cohort, exchange, statistics, streaming

ROOT = cohort.FOLDER / "cadence"
CASES = ("baseline", "longer", "wider", "expanded")
LABELS = ("Original", "Longer", "Wider", "Wider + longer")
ARMS = ("requested", "always", "once", *(f"trade-{j}" for j in range(exchange.TAPES)))
WINDOWS = 250
PRICE = 0.25
TESTS = {
    "always": "Requested − Always, wider + longer",
    "traded": "Requested − Traded, wider + longer",
    "width": "Wider + longer − Longer, requested",
    "interaction": "Change in width effect, requested vs always",
}


def path(case, i):
    if i not in capacity.FITS or case not in CASES:
        raise ValueError("Unregistered timing comparison")
    return ROOT / f"{case}-{i}.npz"


def starts(i):
    first = 1170000 + cohort.LIVES * capacity.FITS.index(i)
    return list(range(first, first + cohort.LIVES))


def metadata(case, i, seeds, checkpoint):
    return {
        "case": case,
        "fit": i,
        "starts": seeds,
        "source": archive.digest(checkpoint),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "fields": streaming.FIELDS,
        "arms": ARMS,
        "price": PRICE,
        "windows": WINDOWS,
        "rounds": exchange.ROUNDS,
    }


def identity(case, i):
    return metadata(case, i, starts(i), capacity.path(case, i, "online"))


def visit(job, *, seeds=None, packed=False):
    net, i, b, d = job
    if seeds is None:
        seeds = starts(i)
    tested = net
    if packed:
        from .fast_projection import for_visit

        tested = for_visit(net, b, seeds[0])

    def drive(plan=None):
        # Generate the actual requests and their reward on the reference path.
        # Only the five prescribed schedules can use the checked CPU implementation.
        model = net if plan is None else tested
        row, used = streaming.rollout(model, b, seeds, d, price=PRICE, schedule=plan, length=WINDOWS)
        if plan is not None and not np.array_equal(plan, used):
            raise ValueError("Did not spend the prescribed calls")
        if not np.isin(used, (1, 2)).all():
            raise ValueError("Invalid call count")
        return row, used.astype(np.uint8)

    initial, calls = drive()
    other = [np.full_like(calls, n) for n in (2, 1)]
    other.extend(exchange.schedules(i, b, d, calls))
    results = [(initial, calls), *(drive(plan) for plan in other)]
    return tuple(np.stack(col) for col in zip(*results, strict=True))


def check(v, calls):
    dims = (len(archive.BODIES), len(archive.DELAYS), len(ARMS))
    if (
        v.shape != (*dims, cohort.LIVES, len(streaming.FIELDS))
        or not np.isfinite(v).all()
        or calls.shape != (*dims, WINDOWS, cohort.LIVES)
        or calls.dtype != np.uint8
        or not np.isin(calls, [1, 2]).all()
        or not (calls[:, :, 1] == 2).all()
        or not (calls[:, :, 2] == 1).all()
    ):
        raise ValueError("Unexpected clock, shape or readings")
    for axis in (-1, -2):
        budgets = calls.sum(axis)
        if not (budgets[:, :, 3:] == budgets[:, :, :1]).all():
            raise ValueError("Trade changed the number of calls per instant or per life")
    if (
        not np.array_equal(v[..., 5], calls.mean(-2))
        or (abs(v[..., :3]) > 1.000001).any()
        or (v[..., 3:] < 0).any()
        or (v[..., 3] % 1).any()
        or (v[..., 4] > 1.000001).any()
        or (v[..., 6] > 1.000001).any()
        or (v[..., 7] > 2.000001).any()
        or v[:, :, 2, :, 7].any()
    ):
        raise ValueError("Impossible reward, request count or movement")


def read_trial(dest, expected):
    i = expected["fit"]
    with np.load(dest, allow_pickle=False) as data:
        if set(data) != {*expected, "values", "calls"} or any(
            not np.array_equal(data[k], v) for k, v in expected.items()
        ):
            raise ValueError("Changed weights or test conditions")
        v, calls = data["values"], data["calls"]
    check(v, calls)
    for (b, body), (d, delay) in product(enumerate(archive.BODIES), enumerate(archive.DELAYS)):
        if not np.array_equal(calls[b, d, 3:], exchange.schedules(i, body, delay, calls[b, d, 0])):
            raise ValueError("Unexpected trade despite matching counts")
    return v, calls


def read(case, i):
    return read_trial(path(case, i), identity(case, i))


def collect(pool, net, dest, expected, *, resume, replay, packed=False):
    i = expected["fit"]
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read_trial(dest, expected)
        return
    original = read_trial(dest, expected) if replay else None
    jobs = product([net], [i], archive.BODIES, archive.DELAYS)
    rows = pool.map(partial(visit, seeds=expected["starts"], packed=packed), jobs)
    v, calls = [
        np.stack(col).reshape(len(archive.BODIES), len(archive.DELAYS), *col[0].shape)
        for col in zip(*rows, strict=True)
    ]
    check(v, calls)
    if replay:
        for new, old in zip((v, calls), original, strict=True):
            np.testing.assert_array_equal(new, old)
    else:
        archive.output(dest, values=v, calls=calls, **expected)
        read_trial(dest, expected)
    print("Replayed" if replay else "Measured", dest.name, flush=True)


def measure(pool, case, i, *, resume, replay):
    net = capacity.model(case, i, "online")
    collect(pool, net, path(case, i), identity(case, i), resume=resume, replay=replay)


def validate():
    files = {path(k, i) for k, i in product(CASES, capacity.FITS)}
    if set(ROOT.rglob("*.npz")) != files:
        raise ValueError("Missing or unexpected timing archives")
    for k, i in product(CASES, capacity.FITS):
        capacity.model(k, i, "online")
        read(k, i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def comparisons(records):
    def score(case, arm):
        return capacity._scores(records[case], arm)

    learned = score("expanded", "requested")
    full = score("expanded", "always")
    width = learned - score("longer", "requested")
    return capacity._family(
        {
            "always": learned - full,
            "traded": learned - score("expanded", "traded"),
            "width": width,
            "interaction": width - (full - score("longer", "always")),
        }
    )


def describe(data):
    v, calls = (np.stack(col) for col in zip(*data, strict=True))
    values = {k: v[:, :, :, n] for n, k in enumerate(ARMS[:3])}
    values["traded"] = v[:, :, :, 3:].mean(3)
    records = {k: statistics.summary(a) for k, a in values.items()}
    for k, a in values.items():
        records[k]["extra_calls"] = float(a[:, statistics.EXTRA, ..., 5].mean())
    # Each trade is a complete visit. Count events first, then average the
    # three totals. Rounding the mean schedule to whole events loses information.
    for delay, field in enumerate(("ordinary", "delayed_failures")):
        records["traded"][field] = {
            body: float(v[:, archive.BODIES.index(body), delay, 3:, :, 3].sum()) / exchange.TAPES
            for body in statistics.FAILURES
        }
    tapes = calls[:, statistics.MAIN]
    # Online training sees 32 pairs of movements before starting a new life.
    records["requested"]["by_age"] = {
        f"{start + 1}–{min(start + 32, WINDOWS)}": float((tapes[:, :, :, 0, start : start + 32] == 2).mean())
        for start in range(0, WINDOWS, 32)
    }
    moved = float((tapes[:, :, :, 3:] != tapes[:, :, :, :1]).mean())
    return records, moved


def time_table(records, labels):
    """Keep actual request times separate from the coarser archived reward windows."""
    from .tables import number, table

    names = tuple(next(iter(records.values()))["requested"]["by_age"])
    return "\n\n".join(
        [
            "## Does the behavior last beyond a training episode?",
            (
                "In online training the network acts for 32 intervals of 80 ms. A test lasts 250 intervals. "
                "Each column shows the fraction of midpoints requested on the seven main bodies in that range of intervals. "
                "This descriptive analysis followed inspection of six timing blocks. The world and the controller both change over time."
            ),
            table(
                "Training|" + "|".join(names),
                [
                    [label, *(f"{records[k]['requested']['by_age'][age]:.1%}" for age in names)]
                    for k, label in labels.items()
                ],
            ),
            (
                "The next table uses the saved reward windows. Early covers roughly the first five seconds, using interval means for the last half interval. "
                "Late covers the last ten seconds exactly. The windows differ from the request bins above."
            ),
            table(
                "Training|Requested early|Always early|Requested late|Always late",
                [
                    [
                        label,
                        *(
                            number(records[k][a][metric], 5)
                            for metric in ("early", "late")
                            for a in ("requested", "always")
                        ),
                    ]
                    for k, label in labels.items()
                ],
            ),
        ]
    )


def summary():
    records = {}
    moved = {}
    for k in CASES:
        records[k], moved[k] = describe([read(k, i) for i in capacity.FITS])
    return {"records": records, "traded": moved, "tests": comparisons(records)}


def results(study):
    from .tables import estimate, number, table

    records = study["records"]
    tests = study["tests"]
    text = [
        "# What if the larger model chooses when to act again?",
        "[Follow-up design](cadence-design.md) · [Scaling comparison](scaling.md) · [Overview](README.md)",
        (
            "We replayed the same checkpoints at four schedules on fresh starts. All first actions are immediate. A second call 40 ms later gets a fresh reading. "
            "The original comparison always takes that reading. Here the network can also decide to skip it. The price input is 0.25. We report physical reward without a cost deduction."
        ),
        "## Seven main bodies",
        "Traded moves requests across lives while keeping the number in each life and at each moment. We average three trades. Calls count network updates per 80 ms. Moved counts the fraction of all midpoint decisions changed by trading.",
    ]
    for section, metric, cost in (
        ("Seven main bodies", "mean", "calls"),
        ("Four additional bodies", "transfer", "extra_calls"),
    ):
        if metric == "transfer":
            text.append("## " + section)
        text.append(
            table(
                "Training|Requested|Traded|Always|Once|Calls" + ("|Moved" if metric == "mean" else ""),
                [
                    [
                        label,
                        *(number(records[k][a][metric]) for a in ("requested", "traded", "always", "once")),
                        number(records[k]["requested"][cost], 3),
                        *([f"{study['traded'][k]:.1%}"] if metric == "mean" else []),
                    ]
                    for k, label in zip(CASES, LABELS, strict=True)
                ],
            )
        )
    text.extend(
        [
            "## Planned follow-up comparisons on the seven main bodies",
            table(
                "Paired change|Reward difference [95% interval]|Improved runs|Adjusted p|Cleared criteria",
                [
                    [
                        name,
                        estimate(tests[k], 5),
                        f"{tests[k]['positive']}/8",
                        number(tests[k]["adjusted"], 6),
                        "yes" if tests[k]["passed"] else "no",
                    ]
                    for k, name in TESTS.items()
                ],
            ),
            (
                "The interaction subtracts the width effect with mandatory readings from the width effect with requested readings. Both use the longer training duration. "
                "A gain over Traded can reflect better use of information. These trials cannot isolate internal thought from sensing."
            ),
            "The first four combined fits motivated this question. We used fresh starts and all eight training pairs, keeping the original results and the four follow-up tests separate.",
            time_table(records, dict(zip(CASES, LABELS, strict=True))),
            "## Main reward in each training block",
            table(
                "Training|Clock|" + "|".join(map(str, capacity.FITS)),
                [
                    [label, a.title(), *(number(v, 5) for v in records[k][a]["blocks"])]
                    for k, label in zip(CASES, LABELS, strict=True)
                    for a in ("requested", "traded", "always", "once")
                ],
            ),
        ]
    )
    return "\n\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--fits", nargs="+", type=int, choices=capacity.FITS, default=capacity.FITS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if (
        args.jobs < 1
        or args.replay
        and args.resume
        or any(len(set(group)) != len(group) for group in (args.cases, args.fits))
    ):
        parser.error("Use positive jobs, distinct fits and methods and --resume only with evaluation")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, k in product(args.fits, args.cases):
            measure(pool, k, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
