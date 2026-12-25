"""Train the existing ranker on two equally sized sets of menus from the same visited states."""

import argparse
import json
from functools import lru_cache, partial
from itertools import product
from time import perf_counter

import numpy as np

from .. import worlds
from ..data import SHAPES
from ..trust import generate, relative, scenes, scoring
from . import dataset, fit, policy, spec

SOURCES = ("baseline", *fit.PRIMARY)
TRAINING = ("ordinary", "mixed")
METHODS = {"blend": "relative-regret", "residual": "relative-residual"}
CASES = {f"{key}-{train}": (case, train) for key, case in METHODS.items() for train in TRAINING}
SCORERS = ("original", *CASES)
FOLDER = spec.DATA / "selectors"
N = dataset.RERANK[0] * len(SHAPES) * len(worlds.FAMILIES) * len(scenes.CUTS)


def assignment(rng, n):
    if n % (2 * len(SOURCES)):
        raise ValueError("Both worlds in every pair must use the same menu family")
    return (rng.permutation(n // 2) % len(SOURCES)).repeat(2)


def extract(generators, world, agent, commands, base, menu, probes, forecasts, probe_scores, rng):
    n, k, m = base.shape
    rows = assignment(rng, n)
    mix = base.copy()
    noise = rng.uniform(-1, 1, (n // 2, k - 9, m)).repeat(2, axis=0)
    for j, key in enumerate(SOURCES[1:], 1):
        which = rows == j
        added = policy.extra(
            key,
            generators[key],
            agent.history[which],
            commands[which],
            probes[which],
            forecasts[which],
            probe_scores[which],
            noise[which],
        )
        mix[which, :9] = probes[which]
        mix[which, 9:] = added
    both = dataset.label(world, np.concatenate((base, mix), axis=1))
    true = np.zeros((n, 2, 21))
    true[:, :, :k] = both.reshape(n, 2, k)
    ordinary = menu.copy()
    mixed = agent.forecast(mix).copy()
    keep = rows == 0
    if not np.allclose(mixed[keep], ordinary[keep], atol=1e-10, rtol=0) or not np.array_equal(
        true[keep, 0], true[keep, 1]
    ):
        raise ValueError("Equal actions produced different supervised outcomes")
    return {"history": agent.history.copy(), "ordinary": ordinary, "mixed": mixed, "labels": true, "source": rows}


def training(init, device):
    import torch

    generators = {key: fit.load(init, key)[0] for key in fit.PRIMARY}
    gather = partial(extract, generators)
    parts = []
    with torch.inference_mode():
        for layout, slot in product(range(len(SHAPES)), range(len(worlds.FAMILIES))):
            parts.extend(dataset.simulate(init, "rerank", layout, slot, device, extract=gather))
    data = dataset.joined(parts)
    counts = np.bincount(data["source"], minlength=4)
    if (
        not (counts == N // 4).all()
        or not np.array_equal(data["source"][::2], data["source"][1::2])
        or not np.array_equal(data["ordinary"][:, :, 0], data["mixed"][:, :, 0])
        or data["ordinary"][:, :, 0].sum() != N * 20
    ):
        raise ValueError("Training allocations do not match")
    return data


def filename(init, key):
    if init not in spec.FITS or key not in CASES:
        raise ValueError("Unknown selector experiment")
    return FOLDER / f"{key}-{init}.npz"


def config(init, key):
    method, train = CASES[key]
    return {
        "init": init,
        "method": method,
        "menus": train,
        "stream": dataset.RERANK[1],
        "states": N,
        "labels": 20 * N,
        "epochs": relative.EPOCHS,
        "batch": relative.BATCH,
        "updates": N * relative.EPOCHS // relative.BATCH,
        "policies": [fit.load(init, k)[1] for k in SOURCES],
    }


@lru_cache(maxsize=64)
def load(init, key):
    if key == "original":
        rank, digest = spec.rank(init)
        return rank.rule, digest
    target = filename(init, key)
    meta = json.loads(target.with_suffix(".json").read_text())
    with np.load(target, allow_pickle=False) as raw:
        weights = dict(raw)
    if (
        meta["config"] != config(init, key)
        or meta["sha256"] != generate.digest(weights)
        or not all(np.isfinite(v).all() for v in weights.values())
        or fit.count(weights) != (817 if key.startswith("residual") else 801)
    ):
        raise ValueError("Unexpected shared selector or training inputs")
    for v in weights.values():
        v.setflags(write=False)
    return scoring.Rule(CASES[key][0], weights), scoring.key(spec.rank(init)[1], key, meta["sha256"])


def check(init):
    sources = set()
    for key in CASES:
        load(init, key)
        meta = json.loads(filename(init, key).with_suffix(".json").read_text())
        sources.add(meta["data"])
    if len(sources) != 1 or len(sources.pop()) != 64:
        raise ValueError("Training histories differ across selectors")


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
    data = training(init, device)
    sha = generate.digest(data)
    for key, (method, train) in CASES.items():
        path = filename(init, key)
        record = path.with_suffix(".json")
        if resume and key in ready:
            load(init, key)
            continue
        w = relative.fit(
            method, data["history"], data[train], data["labels"][:, TRAINING.index(train)], seed=init, device=device
        )
        row = {"config": config(init, key), "data": sha, "sha256": generate.digest(w), "device": device}
        if replay:
            load(init, key)
            if row != json.loads(record.read_text()):
                raise ValueError(f"Training replay differed for {init} {key}")
        else:
            with path.with_suffix(".part").open("wb") as file:
                np.savez(file, **w)
            path.with_suffix(".part").replace(path)
            record.write_text(json.dumps(row, indent=2) + "\n")
    load.cache_clear()
    check(init)
    print(init, sha, round(perf_counter() - start, 2), "s", flush=True)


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
    print("Verified", len(CASES) * len(args.inits), "selector fits")
