"""Additional timing control that preserves front-loading and exact individual call counts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from . import allocation as study
from . import archive, cohort, statistics, streaming

ROUNDS = 64
TAPES = 3
FILE = cohort.DATA / "exchange.npz"


def trade(budget, rng, *, rounds=ROUNDS):
    """Shuffle calls conditional on the number per life and the number per time."""
    budget = np.asarray(budget)
    if budget.ndim != 2 or budget.size == 0 or rounds < 1 or not np.isin(budget, [1, 2]).all():
        raise ValueError("Expected a time by life schedule of ones and twos")
    out = budget.copy()
    for _ in range(rounds):
        order = rng.permutation(out.shape[1])
        for a, b in zip(order[::2], order[1::2]):
            different = np.flatnonzero(out[:, a] != out[:, b])
            if len(different) > 1:
                out[different, a] = rng.permutation(out[different, a])
                out[different, b] = 3 - out[different, a]
    for axis in (0, 1):
        if not np.array_equal(out.sum(axis), budget.sum(axis)):
            raise ValueError("Temporal or per-life budget changed")
    return out


def schedules(i, b, d, calls):
    return np.stack(
        [trade(calls, np.random.default_rng([66631, i, n, archive.BODIES.index(b), d])) for n in range(TAPES)]
    )


def path(i, b, d):
    return study.ROOT / "exchange" / f"{i}-{b}-{d}.npz"


def labels(i, b, d):
    return {
        "block": archive.digest(study.case(i, b, d)[0]),
        "source": archive.digest(study.path(i)),
        "rounds": ROUNDS,
        "tapes": TAPES,
        "seed": i,
        "body": b,
        "delay": d,
    }


def load(i, b, d):
    with np.load(path(i, b, d), allow_pickle=False) as data:
        if any(not np.array_equal(data[k], v) for k, v in labels(i, b, d).items()):
            raise ValueError("Unexpected original schedule or model")
        return data["values"], data["calls"]


def measure(job):
    i, b, d, resume = job
    if resume and path(i, b, d).exists():
        load(i, b, d)
        return
    _, budget = study.load(i, b, d)
    net = study.check(study.path(i), i)
    calls = schedules(i, b, d, budget[0])
    records = []
    for plan in calls:
        v, used = streaming.rollout(net, b, study.seeds(i), d, schedule=plan)
        if not np.array_equal(plan, used):
            raise ValueError("Schedule replay failed")
        records.append(v)
    archive.output(path(i, b, d), values=np.stack(records), calls=calls, **labels(i, b, d))


def metadata():
    return dict(**study.metadata(), tapes=TAPES, rounds=ROUNDS, study=archive.digest(study.DATA))


def assemble():
    rows = [load(*j) for j in product(cohort.FITS, archive.BODIES, archive.DELAYS)]
    v, b = map(np.stack, zip(*rows, strict=True))
    values = v.reshape(*study.shape(), TAPES, study.LIVES, len(streaming.FIELDS))
    calls = b.reshape(*study.shape(), TAPES, study.WINDOWS, study.LIVES)
    archive.output(FILE, values=values, calls=calls, **metadata())


def summary():
    base = study.read()[study.METHODS.index("learned")]
    with np.load(study.DATA, allow_pickle=False) as a:
        original = a["calls"][0]
    with np.load(FILE, allow_pickle=False) as data:
        if any(not np.array_equal(data[k], v) for k, v in metadata().items()):
            raise ValueError("Different source for exchange study")
        values, calls = data["values"], data["calls"]
    if (
        values.shape != (*study.shape(), TAPES, study.LIVES, len(streaming.FIELDS))
        or calls.shape != (*study.shape(), TAPES, study.WINDOWS, study.LIVES)
        or not np.isin(calls, [1, 2]).all()
        or not np.isfinite(values).all()
        or np.any(abs(values[..., :3]) > 1.00001)
        or not np.array_equal(values[..., 5], calls.mean(-2))
        or not np.all(calls.sum(-2) == original.sum(-2)[..., None, :])
        or not np.all(calls.sum(-1) == original.sum(-1)[..., None, :])
    ):
        raise ValueError("Invalid calls or measured rewards")
    # Average the diagnostic tapes *within* each block before paired inference.
    other = values.mean(3)
    main = original[:, statistics.MAIN]
    intervals = ((0, 4), (4, 16), (16, 64), (64, 250))
    return {
        "tapes": TAPES,
        "rounds": ROUNDS,
        "mean": float(statistics.endpoint(other).mean()),
        "effect": statistics.effect(statistics.endpoint(base), statistics.endpoint(other)),
        "changed": float((calls[:, statistics.MAIN] != main[:, :, :, None]).mean()),
        "periods": [
            {"first": l, "last": h - 1, "frequency": float(main[..., l:h, :].mean() - 1)} for l, h in intervals
        ],
        "delays": [
            statistics.effect(base[:, statistics.MAIN, j, :, 0], other[:, statistics.MAIN, j, :, 0])
            for j in range(len(archive.DELAYS))
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    a = p.parse_args()
    if len(set(a.fits)) != len(a.fits) or a.jobs < 1:
        p.error("Expected unique blocks and a positive worker count")
    tasks = list(product(a.fits, archive.BODIES, archive.DELAYS, (a.resume,)))
    tasks.sort(key=lambda t: t[1] != "quad")
    with ProcessPoolExecutor(a.jobs) as pool:
        list(pool.map(measure, tasks))
    if tuple(a.fits) == cohort.FITS:
        assemble()
        print(summary())
