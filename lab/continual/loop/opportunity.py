"""One controller, voluntary state updates and an uninterrupted physical clock."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from . import (
    archive,
    between,
    cohort,
    development,
    effects,
    exercises,
    policy,
    spare,
    streaming,
)
from .config import CLOCK_FEATURE, SPARE

ROOT = cohort.FOLDER / "spare"
STARTS = tuple(range(361000, 361016))
CONTROL = ("motor_only", "vary", "hold")
CASES = (*CONTROL, *SPARE)
MAIN = (*spare.METHODS, *spare.EXTRA)
FLAG = (*MAIN, "without", "matched")
RATES = ("none", "one", "two")


def schedule(key):
    return replace(effects.schedule("motor_only"), clock=key, cost=SPARE[key][1])


def path(key):
    if key in CONTROL:
        return between.path(key)
    if key not in SPARE:
        raise ValueError("Unknown opportunity condition")
    return ROOT / "models" / (key + ".npz")


def parent():
    return exercises.checkpoint("w3072", development.ROOT)


def model(key, file=None):
    if key in CONTROL:
        return between.model(key, file)
    weights, info = policy.load(file or path(key))
    cfg = schedule(key)
    if (
        info["recipe"] != asdict(cfg)
        or info["step"] != cfg.updates
        or weights.count != 101640 + 2 * cfg.width * int(key in CLOCK_FEATURE)
        or not np.isfinite(info["history"]).all()
        or info["history"][-1][0] != cfg.updates
        or info.get("source", {}).get("sha256") != archive.digest(parent())
    ):
        raise ValueError("Different opportunity schedule or source")
    return weights


def fit(key, *, resume):
    import torch

    from . import train

    if key not in SPARE:
        raise ValueError("The fixed references are archived separately")
    if resume and path(key).exists():
        model(key)
        return
    root = cohort.TRAIN / ("spare-" + key)
    cfg = schedule(key)
    src = root / f"step-{cfg.updates}.npz"
    if not resume or not src.exists():
        train.fit(cfg, root, report=512, initial=parent(), resume=resume)
        torch.cuda.empty_cache()
    model(key, src)
    development.copy_once(src, path(key))
    print("Completed", key, flush=True)


def trial(key):
    if key not in CASES:
        raise ValueError("Unknown opportunity condition")
    return ROOT / "trials" / f"{key}.npz"


def identity(key):
    return {
        "case": key,
        "source": archive.digest(path(key)),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "starts": STARTS,
        "fields": spare.FIELDS,
        "cycles": between.CYCLES,
        "arms": RATES if key in CONTROL else FLAG if key in CLOCK_FEATURE else MAIN,
        "tapes": (spare.CLOCK, spare.AGE),
        "price": 0.25,
        "cap": 2,
        "extra": tuple(spare.EXTRA.values()),
    }


def check(key, rows):
    meta = identity(key)
    if set(rows) != set(meta) | {"values", "counts"} or any(not np.array_equal(rows[k], v) for k, v in meta.items()):
        raise ValueError("Mismatched hardware, command clock, model or starts")
    counts, v = rows["counts"], rows["values"]
    shape = len(archive.BODIES), len(archive.DELAYS), len(meta["arms"])
    if (
        v.shape != (*shape, len(STARTS), len(spare.FIELDS))
        or not np.isfinite(v).all()
        or np.any(abs(v[..., :2]) > 1.00001)
        or np.any(v[..., 2] < 0)
        or np.any(v[..., 2] % 1)
        or np.any(v[..., 4] < 0)
        or np.any(v[..., 4] > 1.00001)
        or counts.shape != (*shape, 2 * between.CYCLES, len(STARTS))
        or counts.dtype != np.uint8
        or not np.array_equal(2 + counts.sum(-2) / between.CYCLES, v[..., 3])
    ):
        raise ValueError("Unexpected call counts or physical measurements")
    for j, k in enumerate(meta["arms"]):
        if k in RATES and np.any(counts[:, :, j] != RATES.index(k)):
            raise ValueError("Fixed number of calls changed")
        if np.any(counts[:, :, j] > spare.EXTRA.get(k, (2, 0.25))[0]):
            raise ValueError("Exceeded the available opportunities")
    if key not in CONTROL:
        if key in CLOCK_FEATURE and not np.array_equal(counts[:, :, 0], counts[:, :, FLAG.index("matched")]):
            raise ValueError("Flag suppression changed the matched tape")
        for b, d in product(range(len(archive.BODIES)), range(len(archive.DELAYS))):
            tape = counts[b, d]
            for k, plan in spare.schedules(tape[0], STARTS).items():
                if not np.array_equal(plan, tape[MAIN.index(k)]):
                    raise ValueError("Incorrect assignment of matched work")


def read(key):
    with np.load(trial(key), allow_pickle=False) as data:
        rows = dict(data)
    check(key, rows)
    return rows


def without_flag(net):
    """Keep the original matrix shape, changing only the clock input column."""
    if not net.time_feature:
        raise ValueError("Missing timing feature")
    weights = net.mix.copy()
    weights[:, -1] = 0
    return replace(net, mix=weights)


def _run(args):
    key, body, d = args
    w = model(key)
    if key in CONTROL:
        samples = [
            spare.visit(
                w,
                body,
                STARTS,
                d,
                cycles=between.CYCLES,
                override=np.full((2 * between.CYCLES, len(STARTS)), depth, np.uint8),
            )
            for depth in range(3)
        ]
    else:
        samples = spare.compare(w, body, STARTS, d, cycles=between.CYCLES)
        samples.update(spare.extrapolate(w, body, STARTS, d, cycles=between.CYCLES))
        if key in CLOCK_FEATURE:
            muted = without_flag(w)
            samples["without"] = spare.visit(muted, body, STARTS, d, cycles=between.CYCLES)
            samples["matched"] = spare.visit(
                muted, body, STARTS, d, cycles=between.CYCLES, override=samples["learned"][1]
            )
        samples = [samples[k] for k in (FLAG if key in CLOCK_FEATURE else MAIN)]
    return tuple(np.stack(x) for x in zip(*samples, strict=True))


def collect(pool, key, *, resume, replay):
    if not replay and trial(key).exists():
        if not resume:
            raise FileExistsError(trial(key))
        model(key)
        read(key)
        return
    original = read(key) if replay else None
    samples = pool.map(_run, product([key], archive.BODIES, archive.DELAYS))
    data = identity(key)
    for field, sets in zip(("values", "counts"), zip(*samples, strict=True), strict=True):
        a = np.stack(sets)
        data[field] = a.reshape(len(archive.BODIES), len(archive.DELAYS), *a.shape[1:])
    check(key, data)
    if replay:
        for field in ("values", "counts"):
            np.testing.assert_array_equal(original[field], data[field])
    else:
        archive.output(trial(key), **data)
    print("Replayed" if replay else "Measured", key, flush=True)


def validate():
    inventory = set()
    for key in CASES:
        model(key)
        read(key)
        inventory.add(trial(key))
        if key in SPARE:
            inventory.add(path(key))
    # The additional conditional exchanges have a separate, exact inventory.
    if {p for p in ROOT.rglob("*.npz") if p.parent != ROOT / "exchange"} != inventory:
        raise ValueError("Unexpected opportunity archive")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(rows):
    v = rows["values"]
    n = len(streaming.MAIN)
    scores = {}
    for j, k in enumerate(rows["arms"]):
        a = v[:n, :, j]
        x = rows["counts"][:n, :, j]
        scores[str(k)] = {
            "mean": float(a[..., 0].mean()),
            "late": float(a[..., 1].mean()),
            "transfer": float(v[n:, :, j, :, 0].mean()),
            "delays": a[..., 0].mean((0, 2)).tolist(),
            "starts": a[..., 0].mean((0, 1)).tolist(),
            "extra": float(x.mean()),
            "none": float((x == 0).mean()),
            "several": float((x >= 2).mean()),
            "failures": int(a[..., 2].sum()),
            "bodies": dict(zip(archive.BODIES, v[:, :, j, :, 0].mean((1, 2)).tolist(), strict=True)),
        }
    return scores


def summary():
    return {key: summarize(read(key)) for key in CASES}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    for k in ("train", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--cases", nargs="+", choices=CASES)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.train:
        for k in args.cases or SPARE:
            fit(k, resume=args.resume)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for k in args.cases or CASES:
                collect(pool, k, resume=args.resume, replay=args.replay)
