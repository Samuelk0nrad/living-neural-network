"""Paired test of a separate physics stage. Equal updates and equal goal practice."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from . import archive, cohort, drive, policy

CASES = ("direct", "matched", "longer")
PRE = 2048
STEPS = (PRE, 6144, 8192)


def schedule(init):
    return replace(cohort.recipe("base", init), pretrain=PRE)


def seeds(init):
    return [s + 10000 for s in cohort.seeds(init)]


def files(init, step, *, cache=False):
    if cache:
        return cohort.TRAIN / f"physics-{init}" / f"step-{step}.npz"
    return cohort.MODELS / f"physics-{init}-{step}.npz"


def read(init, step, *, cache=False):
    net, meta = policy.load(files(init, step, cache=cache))
    if (
        meta["recipe"] != asdict(schedule(init))
        or meta["step"] != step
        or meta.get("source") is not None
        or not np.isfinite(meta["history"]).all()
        or meta["history"][-1][0] != step
    ):
        raise ValueError("Wrong pretraining experiment")
    return net


def fit(init, resume):
    import torch

    from . import train

    if not resume or any(not files(init, t, cache=True).is_file() for t in STEPS):
        train.fit(schedule(init), files(init, PRE, cache=True).parent, report=512, resume=resume)
        torch.cuda.empty_cache()
    for t in STEPS:
        read(init, t, cache=True)


def export(init):
    for step in STEPS:
        read(init, step, cache=True)
        src = files(init, step, cache=True)
        dst = files(init, step)
        dst.parent.mkdir(exist_ok=True, parents=True)
        if dst.exists() and archive.digest(dst) != archive.digest(src):
            raise ValueError("Training file changed")
        if not dst.exists():
            dst.with_suffix(".part").write_bytes(src.read_bytes())
            dst.with_suffix(".part").replace(dst)


def models(init):
    return (archive.location("base", init), *(files(init, t) for t in STEPS))


def data():
    return {
        "cases": CASES,
        "fits": cohort.FITS,
        "steps": STEPS,
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "fields": archive.RESULTS,
        "seeds": [seeds(i) for i in cohort.FITS],
        "sources": [[archive.digest(f) for f in models(i)] for i in cohort.FITS],
    }


def visit(job):
    i, b, d = job
    nets = [archive.checkpoint("base", i), read(i, 6144), read(i, 8192)]
    return np.stack([drive.group(net, b, seeds(i), d) for net in nets])


def collect(jobs):
    tasks = list(product(cohort.FITS, archive.BODIES, archive.DELAYS))
    with ProcessPoolExecutor(jobs) as pool:
        x = np.stack(list(pool.map(visit, tasks)))
    cube = x.reshape(len(cohort.FITS), len(archive.BODIES), len(archive.DELAYS), len(CASES), cohort.LIVES, -1)
    archive.output(cohort.DATA / "pretraining.npz", values=np.moveaxis(cube, 3, 0), **data())


def results():
    with np.load(cohort.DATA / "pretraining.npz", allow_pickle=False) as raw:
        x = raw["values"]
        if (
            any(not np.array_equal(raw[k], v) for k, v in data().items())
            or not np.isfinite(x).all()
            or x.shape != (len(CASES), len(cohort.FITS), len(archive.BODIES), 2, cohort.LIVES, len(archive.RESULTS))
            or (abs(x[..., :3]) > 1.00001).any()
            or (x[..., 3] % 1).any()
            or (x[..., 3:] < 0).any()
            or (x[..., 4] > 1.00001).any()
        ):
            raise ValueError("Invalid pretraining study")
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--export", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    args = p.parse_args()
    for i in args.fits:
        if args.train:
            fit(i, args.resume)
        if args.export:
            export(i)
    if args.collect:
        collect(args.jobs)
    if args.collect or not (args.train or args.export):
        for name, row in zip(CASES, results(), strict=True):
            print(name, row[:, :7, ..., 0].mean(), row[:, :7, ..., 0].mean((1, 2, 3)).round(5))
