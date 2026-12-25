"""Change how experience is reported, with matched bodies, physical objectives and training tapes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from . import (
    archive,
    cohort,
    development,
    guards,
    policy,
    preference,
    statistics,
    streaming,
    utility,
)
from .config import MESSAGES

CASES = ("mixed", *MESSAGES)
ROOT = cohort.FOLDER / "messages"
FAMILIES = guards.ring.FAMILIES


def init(i):
    return utility.FITS[cohort.FITS.index(i)]


def starts(i):
    base = 870000 + cohort.FITS.index(i) * cohort.LIVES
    return tuple(range(base, base + cohort.LIVES))


def schedule(case, i):
    if case not in MESSAGES:
        raise ValueError("Reuse the original Mixed controller")
    return replace(utility.schedule("mixed", init(i)), variety=MESSAGES[case])


def path(case, i):
    if case not in CASES or i not in cohort.FITS:
        raise ValueError("Unregistered feedback controller")
    if case == "mixed":
        return utility.path(case, init(i))
    return ROOT / "models" / f"{case}-{i}.npz"


def model(case, i, *, file=None):
    if case == "mixed":
        return utility.model(case, init(i))
    net, meta = policy.load(file or path(case, i))
    cfg = schedule(case, i)
    parent = {"sha256": utility.identity("parent", init(i)), "seed": init(i), "step": 3072}
    history = np.asarray(meta["history"])
    if (
        meta["recipe"] != asdict(cfg)
        or meta["step"] != cfg.updates
        or net.count != 101640
        or not np.isfinite(history).all()
        or history.ndim != 2
        or len(history) == 0
        or history[-1, 0] != cfg.updates
        or meta.get("source") != parent
    ):
        raise ValueError("Changed the predecessor, schedule or weights")
    return net


def source(case, i):
    return model(case, i), archive.digest(path(case, i))


def fit(case, i, *, resume):
    import torch

    from . import train

    dst = path(case, i)
    if case == "mixed":
        raise ValueError("The Mixed files are shared")
    if resume and dst.is_file():
        model(case, i)
        return
    utility.model("parent", init(i))
    cfg = schedule(case, i)
    root = cohort.TRAIN / f"messages-{case}-{i}"
    tmp = root / f"step-{cfg.updates}.npz"
    if not resume or not tmp.is_file():
        train.fit(cfg, root, report=512, initial=utility.path("parent", init(i)), resume=resume)
        torch.cuda.empty_cache()
    model(case, i, file=tmp)
    development.copy_once(tmp, dst)
    print("Completed", case, i, flush=True)


def trial(case, i):
    if case not in CASES or i not in cohort.FITS:
        raise ValueError("Unknown observation study")
    return ROOT / "trials" / f"{case}-{i}.npz"


def identity(case, i):
    return {
        "case": case,
        "block": i,
        "init": init(i),
        "source": archive.digest(path(case, i)),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "families": FAMILIES,
        "starts": starts(i),
        "fields": streaming.FIELDS,
        "clock": 40,
        "steps": 500,
        "feedback": ("current", "stale"),
        "windows": ("before", "early", "after"),
    }


def check(case, i, data):
    meta = identity(case, i)
    if set(meta) | {"native", "goals"} != set(data) or any(not np.array_equal(v, data[k]) for k, v in meta.items()):
        raise ValueError("Mismatched block, training file or evaluation clock")
    x, r = data["native"], data["goals"]
    if (
        x.shape != (len(archive.BODIES), len(archive.DELAYS), cohort.LIVES, len(streaming.FIELDS))
        or r.shape != (cohort.LIVES, len(FAMILIES), 2, 3)
        or not np.isfinite(x).all()
        or not np.isfinite(r).all()
        or np.any(abs(x[..., :3]) > 1.00001)
        or np.any(abs(r) > 1.00001)
        or np.any(x[..., 5] != 2)
        or np.any(x[..., 3] < 0)
        or np.any(x[..., 3] % 1)
        or np.any(x[..., 4] < 0)
        or np.any(x[..., 4] > 1.00001)
        or not np.array_equal(r[..., 0, 0], r[..., 1, 0])
    ):
        raise ValueError("Unmatched visits, invalid control rates or rewards")


def read(case, i):
    with np.load(trial(case, i), allow_pickle=False) as data:
        rows = dict(data)
    check(case, i, rows)
    return rows


def _visit(args):
    case, i, b, d = args
    net = model(case, i)
    if b is None:
        return np.stack([preference.reversed_feedback(net, "full", d, family) for family in FAMILIES])
    x, _ = streaming.rollout(net, b, starts(i), d, schedule=np.full((250, cohort.LIVES), 2, np.uint8))
    return x


def collect(pool, case, i, *, resume, replay):
    dst = trial(case, i)
    if dst.exists() and not replay:
        if not resume:
            raise FileExistsError(dst)
        model(case, i)
        read(case, i)
        return
    original = read(case, i) if replay else None
    tests = list(product([case], [i], archive.BODIES, archive.DELAYS))
    extra = [(case, i, None, s) for s in starts(i)]
    values = list(pool.map(_visit, extra + tests))
    native = np.stack(values[len(extra) :]).reshape(len(archive.BODIES), len(archive.DELAYS), cohort.LIVES, -1)
    data = {**identity(case, i), "native": native, "goals": np.stack(values[: len(extra)])}
    check(case, i, data)
    if replay:
        for name in ("native", "goals"):
            np.testing.assert_array_equal(original[name], data[name])
    else:
        archive.output(dst, **data)
    print("Replayed" if replay else "Measured", case, i, flush=True)


def validate():
    inventory = set()
    for case, i in product(CASES, cohort.FITS):
        model(case, i)
        read(case, i)
        inventory.add(trial(case, i))
        if case in MESSAGES:
            inventory.add(path(case, i))
    if inventory != set(ROOT.rglob("*.npz")):
        raise ValueError("Unexpected reward-message records")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(x, r):
    n = len(streaming.MAIN)
    return {
        "main": x[:, :n, ..., 0].mean((1, 2, 3)).tolist(),
        "transfer": x[:, n:, ..., 0].mean((1, 2, 3)).tolist(),
        "failures": int(x[:, :n, ..., 3].sum()),
        "delays": x[:, :n, ..., 0].mean((0, 1, 3)).tolist(),
        "bodies": dict(zip(archive.BODIES, x[..., 0].mean((0, 2, 3)).tolist(), strict=True)),
        "prior": r[..., 0, 0].mean((1, 2)).tolist(),
        "early": r[..., 0, 1].mean((1, 2)).tolist(),
        "after": r[..., 0, 2].mean((1, 2)).tolist(),
        "stale": r[..., 1, 2].mean((1, 2)).tolist(),
        "use": (r[..., 0, 2] - r[..., 1, 2]).mean((1, 2)).tolist(),
    }


def summary():
    records = {}
    for case in CASES:
        rows = [read(case, i) for i in cohort.FITS]
        records[case] = summarize(*(np.stack([d[k] for d in rows]) for k in ("native", "goals")))
    return {
        "records": records,
        "tests": {
            k: {m: statistics.effect(records[k][m], records["mixed"][m]) for m in ("main", "transfer", "after", "use")}
            for k in MESSAGES
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for k in ("train", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    p.add_argument("--cases", nargs="+", choices=CASES)
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=cohort.FITS)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.train:
        for i, k in product(args.fits, args.cases or MESSAGES):
            fit(k, i, resume=args.resume)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i, k in product(args.fits, args.cases or CASES):
                collect(pool, k, i, resume=args.resume, replay=args.replay)
