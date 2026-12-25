"""Equal-budget continuations with different training worlds and lengths of experience."""

import argparse
import math
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product

import numpy as np

from . import archive, changing_motors, cohort, development, duration, policy

ROOT = cohort.FOLDER / "coverage"
FITS = cohort.FITS
TRAIN = ("familiar", "fresh", "continuous", "clear", "lag", "focus")
ALL = ("parent", *TRAIN)
FOLLOWUP = ("twin", "swing", "gentle", "extended", "preserve", "varied")
LONG = ("extended", "preserve", "varied")
REFINEMENT = ROOT.with_name("refinement")
RECOVERY = ROOT.with_name("recovery")
ATTACHED = {"attached": "lag", "attached_focus": "focus"}
BATCHING = ROOT.with_name("batching")
ORDERS = ("reversed", "alternating", "blended", "split")
RESTARTS = ("ramped", "matched_sum")
GROUPING = (*ORDERS, *RESTARTS)
CHANGING = ROOT.with_name("changing")
CHANGES = changing_motors.ALL
MATCHED = ROOT.with_name("matched")
CONTROLS = {"gpu_lag": "lag", "gpu_focus": "focus"}
GPU = (*CONTROLS, *FOLLOWUP, *ATTACHED, *GROUPING, *CHANGES)
EXECUTION = {"device": "cuda", "tf32": True, "fused": True, "graph": True, "version": 1}
RAMP = 128
BATCH = 80
STEPS = 64
UPDATES = 1024
REPORT = 128
THREADS = 4
PARENT = "long_changing"


def compared(case, followup):
    """Keep the original panel and every follow-up tied to their own training device."""
    if followup and case in CONTROLS.values():
        return "gpu_" + case
    return case


def path(case, i):
    if case not in (*ALL, *GPU) or i not in FITS:
        raise ValueError("Unknown coverage checkpoint")
    if case == "parent":
        return duration.path(PARENT, i)
    root = ROOT
    if case in CONTROLS:
        root = MATCHED
    elif case in ATTACHED:
        root = RECOVERY
    elif case in FOLLOWUP:
        root = REFINEMENT
    elif case in GROUPING:
        root = BATCHING
    elif case in CHANGES:
        root = CHANGING
    return root / "models" / f"{case}-{i}.npz"


def folder(case, i):
    path(case, i)
    if case == "parent":
        raise ValueError("Parent already exists")
    prefix = "coverage-gpu" if case in GPU else "coverage"
    return cohort.TRAIN / f"{prefix}-{case}-{i}"


def setting(case):
    if case in CONTROLS:
        return setting(CONTROLS[case])
    if case == "both_long":
        # A separate pilot. Keep the registered short motor-change panel intact.
        return {
            **changing_motors.setting("both_changes"),
            "case": case,
            "version": 7,
            "ordinary_windows": 4,
            "ordinary_offsets": "60% eligible per life, one independent interior change per eligible window",
        }
    if case in CHANGES:
        return changing_motors.setting(case)
    if case in RESTARTS:
        return {"case": case, "windows": 4, "version": 5, "restart": RAMP}
    if case in ORDERS:
        return {"case": case, "windows": 4, "version": 4, "pairing": True}
    if case in ATTACHED:
        return {"case": case, "windows": 4, "version": 3, "attached": True}
    if case in FOLLOWUP:
        return {"case": case, "windows": 4, "version": 2, "preserve": 0.1 if case in ("preserve", "varied") else 0.0}
    if case not in TRAIN:
        raise ValueError("Unknown practice schedule")
    return {"case": case, "windows": 4, "version": 1}


@lru_cache(maxsize=4)
def restart_multipliers(case, updates):
    """Scale each optimizer step while preserving the original cosine schedule."""
    if case not in RESTARTS or updates < RAMP:
        raise ValueError("Expected a complete learning rate ramp")
    ramp = tuple(min(1.0, (j + 1) / RAMP) for j in range(updates))
    if case == "ramped":
        return ramp
    weights = [0.55 + 0.45 * math.cos(math.pi * (j / updates)) for j in range(updates)]
    ratio = math.fsum(r * w for r, w in zip(ramp, weights, strict=True)) / math.fsum(weights)
    return (ratio,) * updates


def schedule(case, i):
    """Match the control layouts. Only Focus spends the second half on the new family."""
    path(case, i)
    old = duration.schedule(PARENT, i)
    if case == "parent":
        return old
    if case in CONTROLS:
        return schedule(CONTROLS[case], i)
    if case in ATTACHED:
        return schedule(ATTACHED[case], i)
    if case in GROUPING or case in CHANGES:
        return schedule("lag", i)
    replay = old.layouts.split(",")
    layouts = []
    for j in (0, 4):
        layouts += ["8x2"] * 4
        layouts += ["8x2"] * 4 if case == "focus" else replay[j : j + 4]
    return replace(
        old,
        batch=BATCH,
        steps=STEPS,
        updates=4 * UPDATES if case in LONG else UPDATES,
        lr=0.0004 if case in (*LONG, "gentle") else 0.0007,
        layouts=",".join(layouts),
        stream=1290000 + FITS.index(i),
    )


def model(case, i, *, file=None):
    if case == "parent":
        if file is not None:
            raise ValueError("Use the registered Long Changing file")
        return duration.model(PARENT, i)
    return snapshot(case, i, schedule(case, i).updates, file or path(case, i))


def snapshot(case, i, step, file, *, retired=False):
    """Check a training prefix without letting it substitute for the scheduled endpoint."""
    cfg = schedule(case, i)
    if case == "parent" or step < REPORT or step > cfg.updates or step % REPORT:
        raise ValueError("Unexpected coverage checkpoint")
    net, info = policy.load(file)
    history = np.asarray(info["history"])
    src = {
        "seed": i,
        "step": duration.schedule(PARENT, i).updates,
        "sha256": archive.digest(path("parent", i)),
        "coverage": setting(case),
        "threads": 1 if case in GPU and not retired else THREADS,
    }
    if case in GPU and not retired:
        src["execution"] = EXECUTION
    if (
        info["recipe"] != asdict(cfg)
        or info["step"] != step
        or info.get("source") != src
        or net.count != 101640
        or any(a.dtype != np.float32 or not np.isfinite(a).all() for a in net.arrays)
        or history.shape != (step // REPORT, 9)
        or not np.isfinite(history).all()
        or not np.array_equal(history[:, 0], np.arange(REPORT, step + 1, REPORT))
        or (history[:, 7:] < 0).any()
        or (history[:, 7:] > 1).any()
    ):
        raise ValueError("Unexpected coverage training run, weights or parent")
    return net


def validate(*, followup=False, recovery=False, batching=False, changing=False, matched=False):
    if sum((followup, recovery, batching, changing, matched)) > 1:
        raise ValueError("Validate one physical practice panel at a time")
    cases, root = (FOLLOWUP, REFINEMENT) if followup else (TRAIN, ROOT)
    if recovery:
        cases, root = tuple(ATTACHED), RECOVERY
    if batching:
        cases, root = GROUPING, BATCHING
    if changing:
        cases, root = CHANGES, CHANGING
    if matched:
        cases, root = tuple(CONTROLS), MATCHED
    inventory = {path(k, i) for i, k in product(FITS, cases)}
    if inventory != set((root / "models").rglob("*.npz")):
        raise ValueError("Unexpected coverage model inventory")
    for i, k in product(FITS, ("parent", *cases)):
        model(k, i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def retired_files():
    """Validate the unscored CPU endpoints retained at the hardware transition."""
    root = cohort.FOLDER / "development" / "cpu-prefix"
    rows = [*product(("twin", "swing", "gentle"), (1240, 1241, 1246)), ("twin", 1247), ("attached", 1240)]
    expected = {root / f"{case}-{i}.npz": (case, i) for case, i in rows}
    if set(root.rglob("*.npz")) != set(expected):
        raise ValueError("Unexpected CPU prefix archive")
    for file, (case, i) in expected.items():
        snapshot(case, i, UPDATES, file, retired=True)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(expected)}


def fit(case, i, *, resume):
    cfg = schedule(case, i)
    spec = setting(case)
    model("parent", i)
    work, dest = folder(case, i), path(case, i)
    if not resume and (work.exists() or dest.exists()):
        raise FileExistsError(dest)
    if not dest.exists():
        import torch

        from . import train

        gpu = case in GPU
        torch.set_num_threads(1 if gpu else THREADS)
        torch.set_flush_denormal(True)

        train.fit(
            cfg,
            work,
            device="cuda" if gpu else "cpu",
            graph=gpu,
            report=REPORT,
            initial=path("parent", i),
            resume=resume,
            record_clipping=True,
            coverage=spec,
            record_limits=i == 1240 and case in ("gpu_lag", "extended"),
        )
        if gpu:
            train.release_graphs()
        last = work / f"step-{cfg.updates}.npz"
        model(case, i, file=last)
        development.copy_once(last, dest)
    model(case, i)
    print("Verified coverage", case, i, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=(*TRAIN, *GPU), default=TRAIN)
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(len(set(group)) != len(group) for group in (args.fits, args.cases)):
        parser.error("Use distinct fits and cases")
    for i, k in product(args.fits, args.cases):
        fit(k, i, resume=args.resume)


if __name__ == "__main__":
    main()
