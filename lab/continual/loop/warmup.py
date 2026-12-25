"""Warm up the existing motor row, then train the whole controller. No inference changes."""

import argparse
from dataclasses import asdict, replace

import numpy as np

from . import archive, capacity, cohort, development, policy, post, pretraining

FITS = cohort.FITS
ROOT = cohort.FOLDER / "warmup"
CASES = ("sequential", "joint", "freeze", "ramp", "rehearse", "joint_rehearse")
STAGES = ("physics", "warm", "goals", "online")
FIRST = 512
LABELS = {
    "sequential": "Sequential",
    "joint": "Immediate joint",
    "freeze": "Motor warm-up",
    "ramp": "Gradual release",
    "rehearse": "Warm-up + rehearsal",
    "joint_rehearse": "Joint + rehearsal",
}


def schedule(i, stage):
    if i not in FITS or stage not in STAGES:
        raise ValueError("Unknown warm-up comparison")
    if stage == "online":
        return post.schedule(i)
    if stage == "physics":
        return pretraining.schedule(i)
    return replace(cohort.recipe("base", i), auxiliary=0.065, compare=1, replay=1, local=4)


def lesson(case):
    """No new metadata on the two original comparison arms."""
    if case not in CASES:
        raise ValueError("Unknown training condition")
    if case in ("sequential", "joint"):
        return None
    return {
        "release": "ramp" if case == "ramp" else "full" if case == "joint_rehearse" else "freeze",
        "prefix": FIRST,
        "rehearsal": 0.065 if case in ("joint_rehearse", "rehearse") else 0.0,
    }


def reused(case, i):
    return case == "sequential" or case == "joint" and i in capacity.FITS


def path(case, i, stage):
    if case not in CASES or i not in FITS or stage not in STAGES:
        raise ValueError("Unknown warm-up checkpoint")
    if stage == "physics":
        return pretraining.files(i, pretraining.PRE)
    if stage != "warm" and reused(case, i):
        if case == "sequential":
            return post.path("physics", i) if stage == "online" else pretraining.files(i, pretraining.STEPS[-1])
        return capacity.path("retain", i, stage)
    return ROOT / "models" / f"{case}-{i}-{stage}.npz"


def goal_step(case):
    return schedule(FITS[0], "goals").updates + (pretraining.PRE if case == "sequential" else 0)


def _check_frozen(net, parent):
    if not (
        np.array_equal(net.mix, parent.mix)
        and np.array_equal(net.mix_bias, parent.mix_bias)
        and np.array_equal(net.read[1:], parent.read[1:])
        and np.array_equal(net.read_bias[1:], parent.read_bias[1:])
    ):
        raise ValueError("Warm-up changed a protected parameter")
    if np.array_equal(net.read[0], parent.read[0]) and net.read_bias[0] == parent.read_bias[0]:
        raise ValueError("The motor row never changed")


def model(case, i, stage, *, file=None):
    """Check training ancestry without importing the training runtime."""
    src = path(case, i, stage)
    if stage == "physics":
        return pretraining.read(i, pretraining.PRE)
    if reused(case, i) and stage != "warm":
        if case == "sequential":
            if stage == "online":
                return post.check(src, "physics", i)
            return pretraining.read(i, pretraining.STEPS[-1])
        return capacity.model("retain", i, stage)

    net, info = policy.load(file or src)
    cfg = schedule(i, stage)
    source = None
    if stage == "online":
        step = cfg.updates
        source = {"sha256": archive.digest(path(case, i, "goals")), "seed": i, "step": goal_step(case)}
    else:
        step = FIRST if stage == "warm" else cfg.updates
        if case == "sequential":
            cfg = pretraining.schedule(i)
            step += pretraining.PRE
        else:
            source = {"sha256": archive.digest(path(case, i, "physics")), "seed": i, "step": pretraining.PRE}
            if lesson(case):
                source["lesson"] = lesson(case)
    history = np.asarray(info["history"])
    if (
        info["recipe"] != asdict(cfg)
        or info["step"] != step
        or info.get("source") != source
        or history.shape != (step // FIRST, 7)
        or not np.isfinite(history).all()
        or not np.array_equal(history[:, 0], np.arange(FIRST, step + 1, FIRST))
    ):
        raise ValueError("Invalid warm-up checkpoint, schedule or predecessor")
    if stage == "warm":
        if case in ("freeze", "rehearse"):
            _check_frozen(net, pretraining.read(i, pretraining.PRE))
        _, final = policy.load(path(case, i, "goals"))
        if info["history"] != final["history"][: len(history)]:
            raise ValueError("The early checkpoint does not match the final goal history")
    return net


def validate():
    sources = set()
    for i in FITS:
        for case in CASES:
            for stage in STAGES:
                model(case, i, stage)
                p = path(case, i, stage)
                if p.parent == ROOT / "models":
                    sources.add(p)
        for before, after in (("freeze", "rehearse"), ("joint", "joint_rehearse")):
            a = model(before, i, "warm")
            b = model(after, i, "warm")
            if any(not np.array_equal(x, y) for x, y in zip(a.arrays, b.arrays, strict=True)):
                raise ValueError("Rehearsal changed the common prefix")
    if sources != set((ROOT / "models").rglob("*.npz")):
        raise ValueError("Incomplete warm-up model inventory")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(sources)}


def fit(case, i, *, resume):
    """Reuse the archived controls, including their 512-update snapshots."""
    model(case, i, "physics")
    if reused(case, i):
        target = path(case, i, "warm")
        if target.is_file() and resume:
            model(case, i, "warm")
            return
        model(case, i, "goals")
        model(case, i, "online")
        seq = case == "sequential"
        folder = cohort.TRAIN / (f"physics-{i}" if seq else f"capacity-retain-{i}-goals")
        if archive.digest(folder / f"step-{goal_step(case)}.npz") != archive.digest(path(case, i, "goals")):
            raise ValueError("Archive the warm step from the identical goal training run")
        src = folder / f"step-{FIRST + pretraining.PRE if seq else FIRST}.npz"
        model(case, i, "warm", file=src)
        development.copy_once(src, target)
        return
    for stage, parent in (("goals", "physics"), ("online", "goals")):
        cfg = schedule(i, stage)
        folder = cohort.TRAIN / f"warmup-{case}-{i}-{stage}"
        target = path(case, i, stage)
        if not resume and (folder.exists() or target.exists()):
            raise ValueError("Check existing files before passing --resume")
        if not target.is_file():
            import torch

            from . import train

            train.fit(
                cfg,
                folder,
                report=FIRST,
                initial=path(case, i, parent),
                resume=resume,
                lesson=lesson(case) if stage == "goals" else None,
            )
            torch.cuda.empty_cache()
            src = folder / f"step-{cfg.updates}.npz"
            model(case, i, stage, file=src)
            development.copy_once(src, target)
        model(case, i, stage)
        if stage == "goals":
            early = path(case, i, "warm")
            if not early.exists():
                src = folder / f"step-{FIRST}.npz"
                model(case, i, "warm", file=src)
                development.copy_once(src, early)
            model(case, i, "warm")
        print("Verified warm-up", case, i, stage, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    for i in args.fits:
        for case in args.cases:
            fit(case, i, resume=args.resume)
