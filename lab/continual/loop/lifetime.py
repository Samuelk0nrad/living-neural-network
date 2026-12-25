"""One controller, identical ongoing worlds and varying lengths of uninterrupted practice."""

import argparse
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from . import archive, capacity, cohort, development, policy

ROOT = cohort.FOLDER / "lifetime"
FITS = capacity.FITS
ORIGINAL = ("longer", "expanded")
FIXED = {"s64": 1, "s256": 4, "s1024": 16, "s4096": 64}
TRAIN = (*FIXED, "varied")
CASES = (*ORIGINAL, *TRAIN)
# The original duration experiment and the companion state-only study
# use separate contrast families, drawing on two identical controls.
COMPANION = ("hold", "clear", "exchange")
ALL_TRAIN = (*TRAIN, *COMPANION)
ALL = (*CASES, *COMPANION)
LABELS = dict(
    zip(CASES, ("Longer", "Wider + longer", "2.56 s", "10.24 s", "40.96 s", "163.84 s", "Mixed lengths"), strict=True)
)
BATCH = 16
STEPS = 64
PARTS = 64
UPDATES = 240
REPORT = 12


def schedule(case, i):
    if i not in FITS or case not in ALL:
        raise ValueError("Unregistered lifetime experiment")
    if case in ORIGINAL:
        return capacity.schedule(case, i, "online")
    base = capacity.schedule("expanded", i, "online")
    return replace(base, batch=BATCH, steps=STEPS, updates=UPDATES, lr=base.lr / 4, stream=1220000 + i)


def setting(case):
    if case not in ALL_TRAIN:
        raise ValueError("Expected a lifetime continuation")
    return {"case": case, "chunks": PARTS, "ticks": STEPS, "version": 2}


def restarts(case, batch, seed):
    """Choose reset times independently of events and behavior. Balance time, not episode count."""
    if case not in ALL_TRAIN or batch < 1:
        raise ValueError("Unknown training schedule or empty batch")
    # This mask belongs to the physical state, the motor queue and the
    # packet history. Only the companion cases treat h separately.
    case = {"hold": "s64", "clear": "s4096", "exchange": "s64"}.get(case, case)
    mask = np.zeros((PARTS, batch), dtype=bool)
    if case in FIXED:
        mask[:: FIXED[case]] = True
        return mask
    if batch % 4:
        raise ValueError("Mixed lengths need a multiple of four streams")
    # Start with a grid of full streams. Randomly keep a quarter intact,
    # split the rest in four, keep a third, then split and keep half.
    rng = np.random.default_rng(seed)
    pending = np.arange(batch)
    durations = [[] for _ in range(batch)]
    for size, divisor in zip(reversed(FIXED.values()), (4, 3, 2, 1), strict=True):
        slots = rng.permutation(pending)
        take = len(slots) // divisor
        for row in slots[:take]:
            durations[row].append(size)
        pending = np.repeat(slots[take:], 4)
    for row, lengths in enumerate(durations):
        rng.shuffle(lengths)
        mask[np.cumsum([0, *lengths[:-1]]), row] = True
    return mask


def donors(batch, seed):
    """Uniform permutations conditioned on changing every immediate donor."""
    if batch < 2:
        raise ValueError("Cannot exchange states with only one stream")
    rng = np.random.default_rng(seed)
    order = np.arange(batch)
    sources = np.empty((PARTS, batch), dtype=np.int64)
    sources[0] = order
    for j in range(1, PARTS):
        while True:
            trial = rng.permutation(order)
            if (trial != order).all():
                sources[j] = trial
                break
    return sources


def initial(i):
    return capacity.path("expanded", i, "online")


def path(case, i):
    schedule(case, i)
    return capacity.path(case, i, "online") if case in ORIGINAL else ROOT / "models" / f"{case}-{i}.npz"


def folder(case, i):
    return cohort.TRAIN / f"lifetime-{case}-{i}"


def model(case, i, *, file=None):
    cfg = schedule(case, i)
    if case in ORIGINAL:
        return capacity.model(case, i, "online", file=file)
    net, meta = policy.load(file or path(case, i))
    source = {
        "sha256": archive.digest(initial(i)),
        "seed": i,
        "step": capacity.step("expanded", i, "online"),
        "lifetime": setting(case),
    }
    rows = np.asarray(meta["history"])
    width = cfg.width
    expected = ((2 * width, 3 * width + 8), (2 * width,), (8, width), (8,))
    if (
        meta["recipe"] != asdict(cfg)
        or tuple(a.shape for a in net.arrays) != expected
        or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in net.arrays)
        or meta["step"] != UPDATES
        or meta.get("source") != source
        or rows.shape != (UPDATES // REPORT, 9)
        or not np.isfinite(rows).all()
        or not np.array_equal(rows[:, 0], np.arange(REPORT, UPDATES + 1, REPORT))
        or (rows[:, 7:] < 0).any()
        or (rows[:, 7:] > 1).any()
    ):
        raise ValueError("Changed weights, lifetime treatment, parent or training measurements")
    return net


def fit(case, i, *, resume):
    spec = setting(case)
    cfg = schedule(case, i)
    model("expanded", i)
    work = folder(case, i)
    dest = path(case, i)
    if not resume and (work.exists() or dest.exists()):
        raise FileExistsError("Verify the existing lifetime run before resuming")
    if not dest.is_file():
        import torch

        from . import train

        train.fit(cfg, work, report=REPORT, initial=initial(i), resume=resume, record_clipping=True, lifetime=spec)
        torch.cuda.empty_cache()
        last = work / f"step-{cfg.updates}.npz"
        model(case, i, file=last)
        development.copy_once(last, dest)
    model(case, i)
    print("Verified lifetime", case, i, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--cases", nargs="+", choices=ALL_TRAIN, default=ALL_TRAIN)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(len(set(group)) != len(group) for group in (args.fits, args.cases)):
        parser.error("Use each model and fit once")
    for i, k in product(args.fits, args.cases):
        fit(k, i, resume=args.resume)


if __name__ == "__main__":
    main()
