"""Preserve original intervention records and extend only how long we observe their consequences."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from . import archive, cohort, confidence, consequence, effects, streaming

ROOT = cohort.FOLDER / "lasting"
SERIES = consequence.FIRST
CASE = "amplified"
EVENTS = 32


def trial(i):
    if i not in cohort.FITS:
        raise ValueError("Unregistered horizon check")
    return ROOT / f"{i}.npz"


def identity(i):
    return {
        "model": archive.digest(SERIES.path(CASE, i)),
        "source": archive.digest(SERIES.trial("native", i)),
        "seeds": SERIES.starts("native", i),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "checks": confidence.CHECKS,
    }


def measure(job):
    i, body, delay = job
    net = consequence.model(SERIES, CASE, i)
    reward, failures, _, forecast, trace = effects.audit(net, body, SERIES.starts("native", i), delay, events=EVENTS)
    return reward, failures, forecast, trace


def check(rows, expected, original):
    lead = len(archive.BODIES), len(archive.DELAYS), cohort.LIVES
    shape = (*lead, len(confidence.CHECKS), effects.ACTIONS)
    fields = {"control": lead, "failures": lead, "forecast": shape, "trace": (*shape, EVENTS)}
    if (
        set(rows) != set(expected) | set(fields)
        or any(not np.array_equal(rows[k], v) for k, v in expected.items())
        or any(rows[k].shape != dims or not np.isfinite(rows[k]).all() for k, dims in fields.items())
        or np.max(abs(rows["trace"])) > 1.00001
    ):
        raise ValueError("Inconsistent action horizons or study identity")
    n = len(streaming.MAIN)
    if tuple(archive.BODIES[:n]) != tuple(streaming.MAIN):
        raise ValueError("Main body order changed")
    j = SERIES.cases.index(CASE)
    for k in ("control", "failures", "forecast", "trace"):
        value = rows[k][:n]
        np.testing.assert_array_equal(value[..., :4] if k == "trace" else value, original[k][j])
    # The transfer archive averages paired rewards repeated for each 20 ms tick.
    # Summing the original 500 events directly changes floating-point order.
    np.testing.assert_allclose(rows["control"][n:], original["transfer"][j, ..., 0], atol=2e-14, rtol=0)
    np.testing.assert_array_equal(rows["failures"][n:], original["transfer"][j, ..., 3])
    first = rows["trace"][:, archive.DELAYS.index(40), ..., 0]
    if np.any(first != first[..., :1]):
        raise ValueError("A command affected a reward before reaching its motor")


def read(i):
    with np.load(trial(i), allow_pickle=False) as src:
        data = dict(src)
    check(data, identity(i), consequence.read(SERIES, i, "native"))
    return data


def collect(pool, i, *, resume, replay):
    dst = trial(i)
    if dst.exists() and not replay:
        if not resume:
            raise FileExistsError(dst)
        read(i)
        return
    original = read(i) if replay else None
    tasks = product([i], archive.BODIES, archive.DELAYS)
    rows = list(pool.map(measure, tasks))
    data = {k: np.asarray(v) for k, v in identity(i).items()}
    for key, values in zip(("control", "failures", "forecast", "trace"), zip(*rows, strict=True), strict=True):
        arr = np.stack(values)
        data[key] = arr.reshape(len(archive.BODIES), len(archive.DELAYS), *arr.shape[1:])
    check(data, identity(i), consequence.read(SERIES, i, "native"))
    if replay:
        for key, array in data.items():
            np.testing.assert_array_equal(array, original[key])
    else:
        archive.output(dst, **data)
    print("Replayed" if replay else "Measured", "longer consequences", i, flush=True)


def validate():
    inventory = {trial(i) for i in cohort.FITS}
    if inventory != set(ROOT.rglob("*.npz")):
        raise ValueError("Missing or unexpected horizon records")
    for i in cohort.FITS:
        consequence.model(SERIES, CASE, i)
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summary():
    from . import time_credit

    n = len(streaming.MAIN)
    values = {"main": [], "extra": []}
    for i in cohort.FITS:
        row = read(i)
        for group, body in (("main", slice(n)), ("extra", slice(n, None))):
            values[group].append(time_credit.block(row["forecast"][body], row["trace"][body]))
    return {k: time_credit.summarize(v) for k, v in values.items()}


def results(study):
    from .time_credit import comparison_tables

    text = [
        "# How long does a good command stay good?",
        "[Design](lasting-design.md) · [Generated practice worlds](time-credit.md) · [Action comparison](consequences.md)",
        "Amplified sent the original command. We changed that one action and followed each branch for another 31 decisions. Forecast uses its 160 ms prediction. The best actual choices know which of seven commands would have worked at the named horizon. No controller received this information.",
    ]
    for k, title in (("main", "Seven main bodies"), ("extra", "Four additional bodies")):
        text.extend(["## " + title, comparison_tables(study[k])])
    return "\n\n".join(text).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for flag in ("evaluate", "replay"):
        action.add_argument("--" + flag, action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=cohort.FITS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.replay and args.resume):
        parser.error("Use positive jobs, distinct fits and resume only during evaluation")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
