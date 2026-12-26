"""Paired fit-level decision and descriptive results for the physics budget study."""

from statistics import fmean

import numpy as np

from ..adaptation import results as tests
from . import archive, statistics, tables
from . import pretrain_scale as study

RESAMPLE = 2210064
MARGIN = 0.01
LABELS = {"short": "2,048 updates", "long": "8,192 updates"}


def primary(change, failures):
    """Pool failures across lags and starts within body. Bootstrap the eight fits only."""
    x = np.asarray(change, dtype=np.float64)
    if x.shape != (len(study.FITS),) or not np.isfinite(x).all():
        raise ValueError("Expected one finite reward change per paired fit")
    if set(failures) != set(statistics.FAILURES) or any(type(n) is not int for n in failures.values()):
        raise ValueError("Expected a failure count change for each tracked body")
    draws = tests.resample(study.FITS, RESAMPLE)
    low, high = np.quantile(x[draws].mean(1), (0.025, 0.975))
    gain, positive = fmean(x), int((x > 0).sum())
    increased = [b for b in statistics.FAILURES if failures[b] > 0]
    return {
        "gain": gain,
        "low": float(low),
        "high": float(high),
        "positive": positive,
        "blocks": x.tolist(),
        "margin": MARGIN,
        "failure_change": failures,
        "increased": increased,
        "passed": bool(positive >= 7 and gain >= MARGIN and low > 0 and not increased),
    }


def _record(x):
    row = statistics.summary(x)
    # Keep a uniform +0.01 exactly on the inclusive boundary after averaging 112 visits.
    row["blocks"] = [fmean(scores.ravel()) for scores in x[:, statistics.MAIN, ..., 0]]
    row["mean"] = fmean(row["blocks"])
    row["failures"] = {b: row["ordinary"][b] + row["delayed_failures"][b] for b in statistics.FAILURES}
    row["body_delays"] = {b: x[:, j, ..., 0].mean((0, 2)).tolist() for j, b in enumerate(archive.BODIES)}
    row["transfer_delays"] = x[:, statistics.EXTRA, ..., 0].mean((0, 1, 3)).tolist()
    return row


def summarize(trials):
    if set(trials) != set(study.FITS):
        raise ValueError("The physics budget decision requires all eight paired fits")
    for x in trials.values():
        study.check_values(x)
    data = np.stack([trials[i] for i in study.FITS])
    records = {case: _record(data[:, j]) for j, case in enumerate(study.CASES)}
    short, long = records["short"], records["long"]
    change = np.subtract(long["blocks"], short["blocks"])
    failures = {b: long["failures"][b] - short["failures"][b] for b in statistics.FAILURES}
    return {
        "fits": list(study.FITS),
        "starts": [study.starts(i) for i in study.FITS],
        "records": records,
        "primary": primary(change, failures),
        "transfer_gain": long["transfer"] - short["transfer"],
    }


def summary():
    return summarize({i: study.read(i) for i in study.FITS})


def results(report):
    rows, test = report["records"], report["primary"]
    short, long = rows["short"], rows["long"]
    number, label, table = tables.number, tables.label, tables.table
    status = "passed" if test["passed"] else "did not pass"
    increased = ", ".join(label(b) for b in test["increased"])
    safety = f"Total failures increased for {increased}." if increased else "No tracked body had more total failures."

    def by_delay(name, a, b):
        return [name, *(number(x) for u, v in zip(a, b, strict=True) for x in (u, v, v - u))]

    lines = [
        "# Does longer physics pretraining improve local control?",
        "[Registered design](pretrain-scale-design.md) · [Scaling study](scaling.md) · [Round 12](README.md)",
        (
            f"**The comparison {status} the registered criteria.** On the seven main bodies, "
            f"mean 20-second reward changed from {number(short['mean'])} to {number(long['mean'])}. "
            f"The paired gain was {tables.estimate(test, 5)} with a 95% interval. "
            f"{test['positive']}/8 fits improved. {safety}"
        ),
        (
            "The rule required at least seven positive fits, a mean gain of at least 0.01, a positive lower "
            "interval limit and no increase in total failures on any tracked body. The interval resamples "
            "the eight paired training fits 20,000 times. All differences subtract Short from Long."
        ),
        "## Equal goal and online practice",
        (
            "Both width-128 models received 6,144 goal updates and 3,072 online updates after physics. "
            "Each pair shared eight fresh starts and both motor delays. Each controller used every 40 ms packet."
        ),
        tables.performance(rows, study.CASES, name=LABELS.__getitem__),
        table(
            "Fit|Short|Long|Gain on seven bodies",
            (
                [i, number(a, 5), number(b, 5), number(delta, 5)]
                for i, a, b, delta in zip(report["fits"], short["blocks"], long["blocks"], test["blocks"], strict=True)
            ),
        ),
        "## Failures by body",
        table(
            "Body|Short 0 / 40 ms|Long 0 / 40 ms|Short total|Long total|Change",
            (
                [
                    label(b),
                    *(f"{r['ordinary'][b]} / {r['delayed_failures'][b]}" for r in (short, long)),
                    short["failures"][b],
                    long["failures"][b],
                    test["failure_change"][b],
                ]
                for b in statistics.FAILURES
            ),
        ),
        "## Reward by motor delay",
        f"The mean gain across the four additional bodies was {number(report['transfer_gain'], 5)}.",
        table(
            "Body|Short 0 ms|Long 0 ms|Gain 0 ms|Short 40 ms|Long 40 ms|Gain 40 ms",
            [
                by_delay("Seven main", short["margins"], long["margins"]),
                by_delay("Four additional", short["transfer_delays"], long["transfer_delays"]),
                *(by_delay(label(b), short["body_delays"][b], long["body_delays"][b]) for b in archive.BODIES),
            ],
        ),
        (
            "The secondary comparisons are descriptive. A longer physics schedule changes the number of examples, "
            "optimizer steps and learning-rate decay together. These visits do not select a controller for deployment."
        ),
    ]
    return "\n\n".join(lines) + "\n"
