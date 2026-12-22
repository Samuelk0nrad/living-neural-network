"""Collect real observation tapes, then label menus in private simulator copies."""

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np

from .. import worlds
from ..data import SHAPES
from . import scenes, spec

SPLITS = {"mini": (16, 10011), "train": (256, 10012), "dev": (64, 10013), "post": (512, 10014), "tune": (128, 10015)}


def digest(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        h.update(str((key, arr.dtype.str, arr.shape)).encode())
        h.update(arr)
    return h.hexdigest()


def branch(scene, options):
    n, k, motors = options.shape
    copies = scene.fork(np.repeat(np.arange(n), k))
    action = options.reshape(-1, motors)
    reading, report, first = copies.step(action)
    _, _, second = copies.step(action)
    rewards = np.zeros((n, spec.WIDTH))
    rewards[:, :k] = (0.5 * (first + second)).reshape(n, k)
    return rewards, reading.reshape(n, k, -1), report.reshape(n, k), first.reshape(n, k)


def menus(net, init, split, layout, slot, device, *, continuation=None, factory=scenes.Scene):
    from .batched import BatchAgent

    n, code = SPLITS[split]
    rng = np.random.default_rng([init, code, layout, slot])
    world = factory(rng, n, layout, worlds.FAMILIES[slot])
    motors = world.body.motors
    agent = BatchAgent(net, world.body.observation, motors, device)
    rows = np.arange(n)
    # Different visitors collect data. Paired worlds always get the same visitor.
    visitor = np.repeat(rng.integers(6, size=n // 2), 2)
    for t in range(scenes.LENGTH):
        candidates = scenes.proposals(rng, n, motors, t)
        k = candidates.shape[1]
        menu = agent.forecast(candidates)
        prior = menu[:, :k, 1:3].mean(2)
        live = menu[:, :k, 3:5].mean(2)
        strategy = np.stack((live, live, prior, prior, (prior + live) / 2))
        idx = strategy[np.minimum(visitor, 4), rows].argmax(1)
        random = np.repeat(rng.integers(k, size=n // 2), 2)
        idx = np.where(visitor == 5, random, idx)
        matched = np.isin(world.kind[::2], ("outlier", "sensor-blip")) & (t <= world.event[::2] + 1)
        if not np.array_equal(idx[::2][matched], idx[1::2][matched]):
            raise ValueError("An indistinguishable pair chose different actions")
        if t in scenes.CUTS:
            result = {
                "history": agent.history.copy(),
                "menu": menu,
                "event": world.event,
                "kind": world.kind,
                "delay": world.body._delay[:, 0],
                "visitor": visitor,
                "layout": np.full(n, layout),
                "family": np.full(n, slot),
                "step": np.full(n, t),
                "episode": rows + (layout * len(worlds.FAMILIES) + slot) * n,
            }
            rewards, reading, report, first = branch(world, candidates)
            if continuation is not None:
                # This RNG is private to the copies. Drawing the next menu
                # must have no effect on the recorded visitor's actions.
                private = np.random.default_rng([init, code, layout, slot, t, 10019])
                result.update(continuation(world, agent, candidates, menu, first, private))
            yield {**result, "rewards": rewards}
        observed, reported, actual = world.step(candidates[rows, idx])
        if t in scenes.CUTS:
            for a, b in ((observed, reading), (reported, report), (actual, first)):
                if not np.array_equal(a, b[rows, idx]):
                    raise ValueError("Branching changed an observed outcome")
        agent.observe(idx, observed, reported)


def folder(init):
    return spec.CACHE / ("pilot" if init == spec.PILOT else str(init))


def collect(init, split, device, resume=False):
    import torch

    out = folder(init)
    out.mkdir(parents=True, exist_ok=True)
    file = out / (split + ".npz")
    net, fingerprint = spec.base(init)
    settings = {
        "init": init,
        "model": fingerprint,
        "split": split,
        "count": SPLITS[split][0],
        "stream": SPLITS[split][1],
        "cuts": list(scenes.CUTS),
        "device": device,
        "version": 1,
    }
    if resume and file.exists() and file.with_suffix(".json").exists():
        check = json.loads(file.with_suffix(".json").read_text())
        if check["settings"] != settings:
            raise ValueError("Cannot reuse a different post-training stream")
        with np.load(file) as arrays:
            if digest(arrays) != check["sha256"]:
                raise ValueError("Changed post-training data")
        return
    start = perf_counter()
    torch.set_num_threads(1)
    with torch.inference_mode():
        blocks = [
            block
            for lay in range(len(SHAPES))
            for slot in range(len(worlds.FAMILIES))
            for block in menus(net, init, split, lay, slot, device)
        ]
    data = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    if not all(np.isfinite(data[k]).all() for k in ("history", "menu", "rewards")):
        raise ValueError("Nonfinite training inputs")
    with file.with_suffix(".part").open("wb") as stream:
        np.savez(stream, **data)
    file.with_suffix(".part").replace(file)
    record = {
        "settings": settings,
        "rows": len(data["history"]),
        "sha256": digest(data),
        "seconds": perf_counter() - start,
    }
    file.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print(file, record["rows"], record["sha256"], round(record["seconds"], 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inits", nargs="+", type=int, default=[spec.PILOT])
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["train", "dev"])
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for seed in args.inits:
        for name in args.splits:
            collect(seed, name, args.device, args.resume)
