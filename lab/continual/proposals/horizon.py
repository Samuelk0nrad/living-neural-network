"""Evaluate the same commands over a longer simulated future during post-training only."""

import argparse
import json
from functools import lru_cache
from importlib import import_module
from itertools import product
from time import perf_counter

import numpy as np

from .. import worlds
from ..data import SHAPES
from ..trust import generate, scoring
from . import dataset, fit, spec

LENGTH = 8
FOLDER = spec.DATA / "horizon"
TARGETS = ("hold", "release")
RECIPES = ("direct-select", "hybrid-utility")
CASES = {f"{kind}-{case}": (kind, case) for kind, case in product(TARGETS, RECIPES)}


def label(world, options):
    n, k, m = options.shape
    copies = world.fork(np.repeat(np.arange(n), k))
    flat = options.reshape(n * k, m)
    _, _, first = copies.step(flat)
    _, _, second = copies.step(flat)
    short = first + second
    released = copies.fork(np.arange(n * k))
    zeros = np.zeros_like(flat)
    extended = short.copy()
    future = short.copy()
    for _ in range(LENGTH - 2):
        extended += copies.step(flat)[2]
        future += released.step(zeros)[2]
    return {
        "returns": short.reshape(n, k) / 2,
        "hold": extended.reshape(n, k) / LENGTH,
        "release": future.reshape(n, k) / LENGTH,
    }


def extract(world, agent, commands, base, menu, probes, forecasts, probe_scores, rng):
    options = dataset.targets(base, rng)
    return dict(history=agent.history.copy(), actions=options, commands=commands.copy(), **label(world, options))


def training(init, device):
    import torch

    original = dataset.load(init, "train")
    parts = {i: [] for i in (1, 2, 3)}
    with torch.inference_mode():
        for layout, slot in product(range(len(SHAPES)), range(len(worlds.FAMILIES))):
            parts[SHAPES[layout][1]].extend(dataset.simulate(init, "train", layout, slot, device, extract=extract))
    blocks = []
    for m, source in enumerate(original, 1):
        fresh = dataset.joined(parts[m])
        for key in ("history", "actions", "commands", "returns"):
            if not np.array_equal(fresh[key], source[key]):
                raise ValueError(f"{key} differs from the original {m}-motor data")
        for key in TARGETS:
            if not np.isfinite(fresh[key]).all() or np.max(abs(fresh[key])) > 1:
                raise ValueError("Unexpected longer targets")
        blocks.append(dict(source, **{key: fresh[key] for key in TARGETS}))
    return blocks


def filename(init, key):
    if init not in spec.FITS or key not in CASES:
        raise ValueError("Unexpected horizon experiment")
    return FOLDER / f"{key}-{init}.npz"


def config(init, key):
    target, case = CASES[key]
    original = json.loads(fit.file(init, case).with_suffix(".json").read_text())
    return {
        "init": init,
        "kind": target,
        "recipe": case,
        "inputs": original["inputs"],
        "schedule": original["schedule"],
        "updates": original["updates"],
        "source": fit.load(init, case)[1],
        "horizon": LENGTH,
    }


@lru_cache(maxsize=64)
def load(init, key):
    path = filename(init, key)
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as raw:
        w = dict(raw)
    original = fit.load(init, CASES[key][1])[0]
    if (
        meta["config"] != config(init, key)
        or meta["sha256"] != generate.digest(w)
        or set(w) != set(original)
        or any(not np.isfinite(v).all() or v.shape != original[name].shape for name, v in w.items())
    ):
        raise ValueError("Incorrect long-horizon proposal weights")
    for v in w.values():
        v.setflags(write=False)
    return w, scoring.key(spec.rank(init)[1], key, meta["sha256"])


def check(init):
    sources = {}
    for key, (target, _) in CASES.items():
        load(init, key)
        meta = json.loads(filename(init, key).with_suffix(".json").read_text())
        if len(meta["labels"]) != 64 or sources.setdefault(target, meta["labels"]) != meta["labels"]:
            raise ValueError("Training labels do not match across approaches")
    if len(set(sources.values())) != len(TARGETS):
        raise ValueError("Long-horizon targets are identical")


def run(init, device, resume, replay):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    FOLDER.mkdir(parents=True, exist_ok=True)
    ready = {
        key for key in CASES if filename(init, key).is_file() and filename(init, key).with_suffix(".json").is_file()
    }
    if resume and len(ready) == len(CASES):
        check(init)
        return
    start = perf_counter()
    blocks = training(init, device)
    print(init, "matched", round(perf_counter() - start, 2), "s", flush=True)
    for key, (kind, case) in CASES.items():
        dest = filename(init, key)
        record = dest.with_suffix(".json")
        if resume and key in ready:
            load(init, key)
            continue
        model = import_module("." + case.partition("-")[0], package=__package__)
        new = [dict(b, returns=b[kind]) for b in blocks]
        w = model.fit(case, new, seed=init, device=device)
        meta = {
            "config": config(init, key),
            "labels": generate.digest({str(i): b[kind] for i, b in enumerate(new)}),
            "sha256": generate.digest(w),
            "device": device,
        }
        if replay:
            load(init, key)
            if meta != json.loads(record.read_text()):
                raise ValueError(f"Different replay at {init} {key}")
        else:
            with dest.with_suffix(".part").open("wb") as file:
                np.savez(file, **w)
            dest.with_suffix(".part").replace(dest)
            record.write_text(json.dumps(meta, indent=2) + "\n")
    load.cache_clear()
    check(init)
    print(init, "trained", round(perf_counter() - start, 2), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inits", nargs="+", type=int, choices=spec.FITS, default=spec.FITS)
    p.add_argument("--device", default="cuda")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--train", action="store_true")
    actions.add_argument("--replay", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.resume and not args.train:
        p.error("Resume applies only to training")
    for init in args.inits:
        if args.train or args.replay:
            run(init, args.device, args.resume, args.replay)
        else:
            check(init)
    print("Verified", len(CASES) * len(args.inits), "longer fits")
