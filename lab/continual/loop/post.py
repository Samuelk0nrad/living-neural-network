"""Paired online practice from a direct or physics-pretrained base."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from . import archive, cohort, policy, pretraining, reference, streaming

CASES = ("direct", "physics")
KINDS = ("rank", *CASES)
METHODS = ("learned", "shuffled", "even", "once", "twice", "stale")
CACHE = cohort.CACHE / "visits" / "post"


def seeds(i):
    return [s + 20000 for s in cohort.seeds(i)]


def initial(case, i):
    if case == "direct":
        return archive.location("base", i)
    if case == "equal":
        return pretraining.files(i, 6144)
    if case == "physics":
        return pretraining.files(i, 8192)
    raise ValueError(case)


def path(case, i):
    if case == "equal":
        return cohort.FOLDER / "equal" / "models" / f"equal-{i}.npz"
    return cohort.MODELS / f"post-{case}-{i}.npz"


def schedule(i):
    return replace(cohort.recipe("stream", i), batch=80)


def check(src, case, i):
    net, meta = policy.load(src)
    if (
        meta["recipe"] != asdict(schedule(i))
        or meta["step"] != 3072
        or not np.isfinite(meta["history"]).all()
        or meta.get("source", {}).get("sha256") != archive.digest(initial(case, i))
    ):
        raise ValueError("Invalid online training source or schedule")
    return net


def fit(case, i, resume):
    import torch

    from . import train

    root = cohort.TRAIN / f"post-{case}-{i}"
    src = root / "step-3072.npz"
    if not resume or not src.exists():
        train.fit(schedule(i), root, report=512, initial=initial(case, i), resume=resume)
        torch.cuda.empty_cache()
    check(src, case, i)
    dst = path(case, i)
    if dst.exists() and archive.digest(dst) != archive.digest(src):
        raise ValueError("Refusing to overwrite an existing fit")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.with_suffix(".part").write_bytes(src.read_bytes())
        dst.with_suffix(".part").replace(dst)


def identity(case, i):
    if case == "rank":
        return archive.identities("controls", i)[0]
    return archive.digest(path(case, i))


def file(case, i, b, d):
    return CACHE / case / f"{i}-{b}-{d}.npz"


def load(case, i, b, d):
    with np.load(file(case, i, b, d), allow_pickle=False) as data:
        if (
            data["source"] != identity(case, i)
            or data["body"] != b
            or data["delay"] != d
            or not np.array_equal(data["seeds"], seeds(i))
        ):
            raise ValueError("Different file, body, delay or starting conditions")
        return data["values"], data["calls"]


def measure(job):
    case, i, b, d, resume = job
    target = file(case, i, b, d)
    if resume and target.exists():
        load(case, i, b, d)
        return
    if case == "rank":
        rank = cohort.RANKS[cohort.FITS.index(i)]
        values = np.array([reference.control(case, rank, b, d, s) for s in seeds(i)])
        calls = np.empty(0, np.uint8)
    else:
        net = check(path(case, i), case, i)
        values, calls = streaming.compare(net, b, seeds(i), d, methods=METHODS)
    archive.output(
        target, source=identity(case, i), values=values, calls=calls.astype(np.uint8), body=b, delay=d, seeds=seeds(i)
    )


def metadata():
    return {
        "cases": CASES,
        "methods": METHODS,
        "fields": streaming.FIELDS,
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "fits": cohort.FITS,
        "seeds": [seeds(i) for i in cohort.FITS],
        "sources": [[identity(c, i) for i in cohort.FITS] for c in KINDS],
    }


def collect(names, fits, jobs, resume):
    tasks = list(product(names, fits, archive.BODIES, archive.DELAYS, (resume,)))
    tasks.sort(key=lambda t: t[2] != "quad")
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(measure, t) for t in tasks]
        for j, q in enumerate(as_completed(futures)):
            q.result()
            if (j + 1) % 24 == 0 or j + 1 == len(tasks):
                print("online practice", j + 1, len(tasks), flush=True)


def assemble():
    shape = (len(cohort.FITS), len(archive.BODIES), len(archive.DELAYS))
    tasks = list(product(cohort.FITS, archive.BODIES, archive.DELAYS))
    rank = np.stack([load("rank", *t)[0] for t in tasks]).reshape(*shape, cohort.LIVES, -1)
    raw = [load(c, *t) for c in CASES for t in tasks]
    v, b = map(np.stack, zip(*raw, strict=True))
    values = np.moveaxis(v.reshape(len(CASES), *shape, len(METHODS), cohort.LIVES, -1), 4, 1)
    calls = b.reshape(len(CASES), *shape, 250, cohort.LIVES)
    archive.output(cohort.DATA / "post.npz", rank=rank, values=values, calls=calls, **metadata())


def results():
    shape = (len(cohort.FITS), len(archive.BODIES), len(archive.DELAYS))
    with np.load(cohort.DATA / "post.npz", allow_pickle=False) as data:
        if any(not np.array_equal(data[k], v) for k, v in metadata().items()):
            raise ValueError("Invalid online comparison metadata")
        x, r, b = data["values"], data["rank"], data["calls"]
    if (
        x.shape != (len(CASES), len(METHODS), *shape, cohort.LIVES, len(streaming.FIELDS))
        or r.shape != (*shape, cohort.LIVES, len(archive.RESULTS))
        or b.shape != (len(CASES), *shape, 250, cohort.LIVES)
        or not np.isin(b, [1, 2]).all()
    ):
        raise ValueError("Invalid measurement shape or budget")
    for v in (x, r):
        if (
            not np.isfinite(v).all()
            or (abs(v[..., :3]) > 1.00001).any()
            or (v[..., 3] < 0).any()
            or (v[..., 3] % 1).any()
            or (v[..., 4] < 0).any()
            or (v[..., 4] > 1.00001).any()
        ):
            raise ValueError("Impossible score, count or power")
    for i, method in enumerate(METHODS):
        target = {"once": 1, "twice": 2}.get(method, b.mean(-2))
        if not (x[:, i, ..., 5] == target).all():
            raise ValueError("Inconsistent neural call budget")
    return x, r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--assemble", action="store_true")
    p.add_argument("--names", nargs="+", choices=KINDS, default=list(KINDS))
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    if args.train:
        for i, c in product(args.fits, args.names):
            if c in CASES:
                fit(c, i, args.resume)
    if args.collect:
        collect(args.names, args.fits, args.jobs, args.resume)
    if args.assemble:
        assemble()
    if args.assemble or not (args.train or args.collect):
        result, prior = results()
        print("Rank", prior[:, :7, ..., 0].mean())
        for c, values in zip(CASES, result, strict=True):
            for m, row in zip(METHODS, values, strict=True):
                print(c, m, row[:, :7, ..., 0].mean())
