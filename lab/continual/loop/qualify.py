"""Run one recorded native study. All evidence is independent of the training environment."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import numpy as np

from . import archive, cohort, drive, reference, streaming

CACHE = cohort.CACHE / "visits"


def file(kind, init, b, d):
    return CACHE / kind / f"{init}-{b}-{d}.npz"


def read_block(kind, init, b, d):
    with np.load(file(kind, init, b, d), allow_pickle=False) as data:
        if (
            not np.array_equal(data["source"], archive.identities(kind, init))
            or not np.array_equal(data["seeds"], list(cohort.seeds(init)))
            or data["body"] != b
            or data["delay"] != d
        ):
            raise ValueError("Wrong method or schedule")
        return data["values"], data["budget"]


def measure(kind, init, b, d, resume):
    dest = file(kind, init, b, d)
    if resume and dest.is_file():
        read_block(kind, init, b, d)
        return
    seeds = cohort.seeds(init)
    budget = np.empty((0,), dtype=np.uint8)
    if kind == "controls":
        rank = cohort.RANKS[cohort.FITS.index(init)]
        values = np.array([[reference.control(k, rank, b, d, s) for s in seeds] for k in archive.REFERENCE])
    elif kind == "single":
        net = archive.checkpoint(kind, init)
        values = drive.group(net, b, seeds, d)[None]
    elif kind == "stream":
        net = archive.checkpoint(kind, init)
        values, budget = streaming.compare(net, b, seeds, d)
    else:
        raise ValueError(kind)
    archive.output(
        dest,
        values=values,
        budget=budget.astype(np.uint8),
        body=b,
        delay=d,
        seeds=list(seeds),
        source=archive.identities(kind, init),
    )


def assemble(kind):
    params = product(cohort.FITS, archive.BODIES, archive.DELAYS)
    rows = [read_block(kind, *k) for k in params]
    x, budget = map(np.stack, zip(*rows, strict=True))
    start = len(cohort.FITS), len(archive.BODIES), len(archive.DELAYS)
    values = np.moveaxis(x.reshape(*start, *x.shape[1:]), 3, 0)
    data = dict(values=values, **archive.metadata(kind))
    if kind == "stream":
        data["budget"] = budget.reshape(*start, 250, cohort.LIVES)
    archive.validate(kind, data)
    archive.output(cohort.DATA / f"{kind}.npz", **data)
    return values


def run(kind, fits, jobs, resume):
    tasks = list(product(fits, archive.BODIES, archive.DELAYS))
    # Feed the heaviest body first rather than leaving a few long tails.
    tasks.sort(key=lambda t: t[1] != "quad")
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(measure, kind, *k, resume) for k in tasks]
        for j, future in enumerate(as_completed(futures)):
            future.result()
            if (j + 1) % 24 == 0 or j + 1 == len(tasks):
                print(kind, j + 1, len(tasks), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=archive.CASES)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--fits", type=int, nargs="+", choices=cohort.FITS, default=list(cohort.FITS))
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.export and args.kind != "controls":
        archive.export(tuple(cohort.STEPS)[: 2 if args.kind == "single" else 3], args.fits)
    if args.collect:
        run(args.kind, args.fits, args.jobs, args.resume)
        if tuple(args.fits) != cohort.FITS:
            return
        assemble(args.kind)
    values = archive.read(args.kind)
    for k, row in zip(archive.CASES[args.kind], values, strict=True):
        print(k, row[:, :7, ..., 0].mean(), row[:, :7, ..., 0].mean((0, 2, 3)))


if __name__ == "__main__":
    main()
