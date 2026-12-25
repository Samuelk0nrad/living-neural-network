"""Independent training recipe and deterministic allocation for the confirmatory cohorts."""

import argparse
import os
import re
from dataclasses import asdict
from pathlib import Path

from .policy import load
from .scale import CACHE, FOLDER

FITS = tuple(range(1240, 1252))
RANKS = tuple(range(1020, 1032))
LIVES = 8
DATA = FOLDER / "data"
MODELS = FOLDER / "models"
TRAIN = CACHE / "fits"

# A replay uses the archived checkpoints and writes only to an isolated cache.
# A fresh Python process is important for worker processes and module defaults.
if _replay := os.environ.get("LIVING_LOOP_REPLAY"):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", _replay):
        raise ValueError("Expected a replay name without path components")
    CACHE = CACHE / "replays" / _replay
    DATA = CACHE / "data"


def seeds(init):
    first = 400000 + LIVES * FITS.index(init)
    return range(first, first + LIVES)


def recipe(name, init):
    from .config import Recipe

    basic = {"seed": init, "width": 128, "attention": 1, "change": 40.0, "bound": 4.0}
    if name == "base":
        return Recipe(
            **basic, stream=init, batch=256, steps=48, lr=0.0014, variety=2, updates=6144, layouts="4x2,2x2,4x2,6x2"
        )
    if name == "single":
        # Reproduce the nominated point on the longer schedule, including
        # its learning rate. Later checkpoints remain development only.
        return Recipe(
            **basic,
            stream=init + 100,
            batch=192,
            steps=64,
            lr=0.0007,
            variety=4,
            updates=6144,
            layouts="4x2,2x2,5x1,8x2,4x2,2x2",
        )
    if name == "stream":
        return Recipe(
            **basic,
            stream=init + 200,
            batch=96,
            steps=64,
            lr=0.0007,
            variety=4,
            updates=3072,
            layouts="4x2,2x2,5x1,8x2,4x2,2x2",
            compare=1,
            replay=1,
            local=4,
            auxiliary=0.065,
            fast=1.0,
            depth=2,
            clock="online",
            cost=0.02,
        )
    raise ValueError(f"Unknown training recipe {name}")


def path(name, init, root=TRAIN):
    return root / f"{name}-{init}" / f"step-{STEPS[name]}.npz"


STEPS = {"base": 6144, "single": 4096, "stream": 3072}
SOURCES = {"base": None, "single": "base", "stream": "single"}


def train(name, init, *, resume=False, root=TRAIN):
    import torch

    from .train import fit

    cfg = recipe(name, init)
    file = path(name, init, root)
    if resume and file.is_file():
        _, info = load(file)
        if info["recipe"] != asdict(cfg) or info["step"] != STEPS[name]:
            raise ValueError("A previous fit has a different recipe")
        return
    initial = path(SOURCES[name], init, root) if SOURCES[name] else None
    fit(cfg, file.parent, initial=initial, report=512, stop=STEPS[name], resume=resume)
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--names", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=list(FITS))
    parser.add_argument("--folder", type=Path, default=TRAIN)
    args = parser.parse_args()
    for init in args.fits:
        for name in args.names:
            train(name, init, resume=args.resume, root=args.folder)
