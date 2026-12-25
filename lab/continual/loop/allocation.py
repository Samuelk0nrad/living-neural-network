"""Paired test of learning to spend an update from its measured future benefit."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from . import archive, cohort, development, policy, post, statistics, streaming

LIVES = 16
WINDOWS = 250
COMPARISONS = ("previous-requests", "previous-full", "previous-matched")
METHODS = (*streaming.METHODS, *COMPARISONS)
ROOT = cohort.CACHE / "visits" / "allocation"
DATA = cohort.DATA / "allocation.npz"


def schedule(i):
    return replace(post.schedule(i), clock="local_value")


def seeds(i):
    start = 450000 + LIVES * cohort.FITS.index(i)
    return list(range(start, start + LIVES))


def path(i):
    return cohort.MODELS / f"allocation-{i}.npz"


def check(file, i):
    net, meta = policy.load(file)
    if (
        meta["recipe"] != asdict(schedule(i))
        or meta["step"] != 3072
        or net.count != 101640
        or not np.isfinite(meta["history"]).all()
        or meta["history"][-1][0] != 3072
        or meta.get("source", {}).get("sha256") != archive.digest(post.initial("physics", i))
    ):
        raise ValueError("Invalid allocation schedule or physics source")
    return net


def fit(i, resume):
    import torch

    from . import train

    root = cohort.TRAIN / f"allocation-{i}"
    src = root / "step-3072.npz"
    if not resume or not src.exists():
        train.fit(schedule(i), root, report=512, initial=post.initial("physics", i), resume=resume)
        torch.cuda.empty_cache()
    check(src, i)
    development.copy_once(src, path(i))
    print("Completed timing fit", i, flush=True)


def controls(net, previous, b, starts, d, *, length=WINDOWS):
    values, calls = streaming.compare(net, b, starts, d, length=length)
    rows = [values]
    extra = None
    for case in COMPARISONS:
        plan = {"previous-full": np.full_like(calls, 2), "previous-matched": calls, "previous-requests": None}[case]
        scores, actual = streaming.rollout(previous, b, starts, d, schedule=plan, length=length)
        if plan is not None and not np.array_equal(actual, plan):
            raise ValueError("A controller ignored an imposed call schedule")
        if plan is None:
            extra = actual
        rows.append(scores[None])
    return np.concatenate(rows), np.stack((calls, extra)).astype(np.uint8)


def validate(values, calls, *, length=WINDOWS):
    if (
        values.ndim < 3
        or values.shape[0] != len(METHODS)
        or values.shape[-1] != len(streaming.FIELDS)
        or calls.shape != (2, *values.shape[1:-2], length, values.shape[-2])
        or not np.isin(calls, [1, 2]).all()
        or not np.isfinite(values).all()
        or np.any(abs(values[..., :3]) > 1.00001)
        or np.any(values[..., 3] < 0)
        or np.any(values[..., 3] % 1)
        or np.any(values[..., 4] < 0)
        or np.any(values[..., 4] > 1.00001)
        or np.any((values[..., 6] < 0) | (values[..., 6] > 1))
        or np.any((values[..., 7] < 0) | (values[..., 7] > 2.00001))
    ):
        raise ValueError("Invalid schedule, score, failure count or energy")
    budgets = calls.mean(-2)
    for row, k in zip(values, METHODS, strict=True):
        expected = {"once": 1, "twice": 2, "previous-full": 2, "previous-requests": budgets[1]}.get(k, budgets[0])
        if not np.all(row[..., 5] == expected):
            raise ValueError(f"{k} used an unmatched budget")


def sources(i):
    return [archive.digest(path(i)), archive.digest(post.path("physics", i))]


def case(i, b, d):
    file = ROOT / f"{i}-{b}-{d}.npz"
    return file, {"seed": i, "starts": seeds(i), "body": b, "delay": d, "methods": METHODS, "sources": sources(i)}


def load(i, b, d):
    file, labels = case(i, b, d)
    with np.load(file, allow_pickle=False) as data:
        if any(not np.array_equal(data[k], v) for k, v in labels.items()):
            raise ValueError("Unexpected starting conditions or timing weights")
        values, calls = data["values"], data["calls"]
    if values.shape != (len(METHODS), LIVES, len(streaming.FIELDS)):
        raise ValueError("Expected one block of the allocation study")
    validate(values, calls)
    return values, calls


def measure(job):
    i, b, d, resume = job
    file, labels = case(i, b, d)
    if resume and file.exists():
        load(i, b, d)
        return
    net = check(path(i), i)
    previous = post.check(post.path("physics", i), "physics", i)
    values, calls = controls(net, previous, b, seeds(i), d)
    validate(values, calls)
    archive.output(file, **labels, values=values, calls=calls)


def metadata():
    return {
        "methods": METHODS,
        "fields": streaming.FIELDS,
        "seeds": [seeds(i) for i in cohort.FITS],
        "sources": [sources(i) for i in cohort.FITS],
        "fits": cohort.FITS,
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "price": 0.25,
    }


def shape():
    return (len(cohort.FITS), len(archive.BODIES), len(archive.DELAYS))


def assemble():
    rows = [load(*t) for t in product(cohort.FITS, archive.BODIES, archive.DELAYS)]
    v, b = map(np.stack, zip(*rows, strict=True))
    values = np.moveaxis(v.reshape(*shape(), len(METHODS), LIVES, -1), 3, 0)
    calls = np.moveaxis(b.reshape(*shape(), 2, WINDOWS, LIVES), 3, 0)
    validate(values, calls)
    archive.output(DATA, **metadata(), values=values, calls=calls)


def read():
    with np.load(DATA, allow_pickle=False) as data:
        if any(not np.array_equal(data[k], v) for k, v in metadata().items()):
            raise ValueError("Unrecognized timing study metadata")
        values, calls = data["values"], data["calls"]
    if values.shape != (len(METHODS), *shape(), LIVES, len(streaming.FIELDS)):
        raise ValueError("Incomplete timing study")
    validate(values, calls)
    return values


def summary():
    rows = dict(zip(METHODS, read(), strict=True))
    relative = {
        k: statistics.effect(statistics.endpoint(rows["learned"]), statistics.endpoint(rows[k])) for k in METHODS
    }
    return {
        "tests": statistics.family({k: relative[k] for k in statistics.TIMING}),
        "records": {k: statistics.summary(v) for k, v in rows.items()},
        "differences": relative,
        "by_delay": [
            {
                k: statistics.effect(rows["learned"][:, statistics.MAIN, j, :, 0], rows[k][:, statistics.MAIN, j, :, 0])
                for k in statistics.TIMING
            }
            for j in range(len(archive.DELAYS))
        ],
    }


def collect(fits, jobs, resume):
    tasks = list(product(fits, archive.BODIES, archive.DELAYS, (resume,)))
    tasks.sort(key=lambda t: t[1] != "quad")
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(measure, t) for t in tasks]
        for j, q in enumerate(as_completed(futures)):
            q.result()
            if (j + 1) % 22 == 0:
                print("Compared schedules", j + 1, len(tasks), flush=True)
    if tuple(fits) == cohort.FITS:
        assemble()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true")
    action.add_argument("--evaluate", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    a = p.parse_args()
    if len(set(a.fits)) != len(a.fits) or a.jobs < 1:
        p.error("Expected unique blocks and a positive worker count")
    if a.train:
        for i in a.fits:
            fit(i, a.resume)
    else:
        collect(a.fits, a.jobs, a.resume)
