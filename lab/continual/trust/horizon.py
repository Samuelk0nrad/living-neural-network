"""Study outcomes after releasing the two proposed commands to the same planner."""

import argparse
import json
from copy import copy
from time import perf_counter

import numpy as np

from .. import worlds
from ..data import SHAPES
from . import generate, scenes, scoring, spec

FIELDS = ("indices", "return2", "return10")


def duplicate(agent):
    """Branch the frozen pre-action state including pending scores. Weights stay shared."""
    import torch

    branch = copy(agent)
    branch.rows = torch.arange(len(agent.history) * 2, device=agent.device)
    branch.history = np.repeat(agent.history, 2, axis=0)
    branch.menu = np.repeat(agent.menu, 2, axis=0)
    for name in ("now", "past", "memory", "first", "actions", "fit"):
        setattr(branch, name, getattr(agent, name).repeat_interleave(2, dim=0))
    return branch


def continuation(world, agent, candidates, menu, first, rng):
    n, _, m = candidates.shape
    indices = np.stack([scoring.choose(menu, x) for x in scoring.endpoints(menu)], axis=1)
    pair = world.fork(np.repeat(np.arange(n), 2))
    learner = duplicate(agent)
    choices = indices.ravel()
    track = np.empty((n * 2, 10))
    row = np.arange(n * 2)
    for t in range(10):
        if t == 0:
            action = candidates[np.repeat(np.arange(n), 2), choices]
        else:
            options = np.repeat(scenes.proposals(rng, n, m, pair.time), 2, axis=0)
            future = learner.forecast(options)
            choices = scoring.choose(future, scoring.endpoints(future)[1])
            action = options[row, choices]
        readings, reported, track[:, t] = pair.step(action)
        if t == 0 and not np.array_equal(track[:, 0], first[np.repeat(np.arange(n), 2), choices]):
            raise ValueError("The continuation did not start with the same held command")
        if t < 9:
            learner.observe(choices, readings, reported)
    same = indices[:, 0] == indices[:, 1]
    if not np.array_equal(track[::2][same], track[1::2][same]):
        raise ValueError("The same command produced two outcomes")
    return {"indices": indices, "return2": track[:, :2].mean(1).reshape(n, 2), "return10": track.mean(1).reshape(n, 2)}


def collect(init, split, device, resume):
    import torch

    folder = generate.folder(init)
    path = folder / ("tails.npz" if split == "post" else split + "-tails.npz")
    record = json.loads((folder / (split + ".json")).read_text())
    source = record["sha256"]
    net, fingerprint = spec.base(init)
    if record["settings"]["model"] != fingerprint or record["settings"]["device"] != device:
        raise ValueError("Use the device and weights that generated the held labels")
    if resume and path.exists() and path.with_suffix(".json").exists():
        info = json.loads(path.with_suffix(".json").read_text())
        with np.load(path, allow_pickle=False) as file:
            if source != str(file["source"]) or info["sha256"] != generate.digest(file):
                raise ValueError("Stale continuation labels")
        return
    torch.set_num_threads(1)
    start = perf_counter()
    with torch.inference_mode():
        blocks = [
            b
            for i in range(len(SHAPES))
            for slot in range(len(worlds.FAMILIES))
            for b in generate.menus(net, init, split, i, slot, device, continuation=continuation)
        ]
    data = {k: np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
    tails = {k: data.pop(k) for k in FIELDS}
    if generate.digest(data) != source:
        raise ValueError("Replanning changed the actual histories")
    tails["source"] = np.array(source)
    with path.with_suffix(".part").open("wb") as stream:
        np.savez(stream, **tails)
    path.with_suffix(".part").replace(path)
    info = {
        "init": init,
        "source": source,
        "rows": len(data["history"]),
        "sha256": generate.digest(tails),
        "seconds": perf_counter() - start,
        "device": device,
    }
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(init, split, info["sha256"], round(info["seconds"], 2), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inits", nargs="+", type=int, default=spec.FITS)
    parser.add_argument("--split", choices=generate.SPLITS, default="post")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for seed in args.inits:
        collect(seed, args.split, args.device, args.resume)
