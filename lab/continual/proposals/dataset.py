"""Paired action proposals and true two-interval rewards from training worlds."""

import argparse
import json
from itertools import product
from time import perf_counter

import numpy as np

from .. import worlds
from ..data import SHAPES
from ..trust import generate, integrated, scenes
from . import policy, spec

SPLITS = {"pilot": (64, 11002), "dev": (32, 11003), "train": (256, 11004)}
RERANK = (256, 11015)
WIDTH = 65
FIELDS = ("history", "commands", "probes", "forecasts", "probe_scores", "actions", "returns", "wide_forecasts")


def label(world, options):
    n, k, m = options.shape
    copies = world.fork(np.repeat(np.arange(n), k))
    flat = options.reshape(n * k, m)
    _, _, first = copies.step(flat)
    _, _, second = copies.step(flat)
    return ((first + second) / 2).reshape(n, k)


def targets(base, rng):
    n, k, m = base.shape
    order = policy.probe_indices(k)
    rest = [j for j in range(k) if j not in order]
    # One half of the extra directions are uniform, one half radius-square.
    pairs = (WIDTH - k) // 2
    x = rng.uniform(-1, 1, (n // 2, pairs, m))
    x[:, ::2] *= np.max(abs(x[:, ::2]), axis=-1, keepdims=True)
    y = x.repeat(2, axis=0)
    return np.concatenate([base[:, order + rest], y, -y], axis=1)


def simulate(init, split, layout, slot, device, methods=None, *, proposer=policy.extra, extract=None):
    from ..trust.batched import BatchAgent

    n, stream = RERANK if split == "rerank" and extract is not None else SPLITS[split]
    rank, _ = spec.rank(init)
    rng = np.random.default_rng([init, stream, layout, slot])
    world = integrated.Scene(rng, n, layout, worlds.FAMILIES[slot])
    motors = world.body.motors
    agent = BatchAgent(rank.net, world.body.observation, motors, device)
    rows = np.arange(n)
    commands = np.zeros((n, 16, motors))
    visitor = rng.integers(4, size=n // 2).repeat(2)
    for t in range(scenes.CUTS[-1] + 1):
        base = scenes.proposals(rng, n, motors, t)
        k = base.shape[1]
        menu = agent.forecast(base)
        scores = rank.rule.scores(agent.history, menu)[:, :k]
        picked = scores.argmax(1)
        if split != "dev":
            picked = np.where(visitor == 2, menu[:, :k, 1:3].mean(-1).argmax(1), picked)
            picked = np.where(visitor == 3, rng.integers(k, size=n // 2).repeat(2), picked)
        if t in scenes.CUTS:
            select = policy.probe_indices(k)
            probes = base[:, select]
            forecasts = menu[:, select, 1:]
            probe_scores = policy.ranked(rank.rule, agent.history, forecasts)
            private = np.random.default_rng([init, stream, layout, slot, t, 11005])
            saved = (agent.actions, agent.menu, agent.fit, agent.first)
            if extract is not None:
                # The driver is restored below, so labelling other commands cannot change its trajectory.
                yield extract(world, agent, commands, base, menu, probes, forecasts, probe_scores, private)
            elif methods is None:
                actions = targets(base, private)
                wide = agent.forecast(actions)[:, :, 1:]
                if not np.allclose(wide[:, :9], forecasts, atol=1e-9, rtol=0):
                    raise ValueError(
                        f"Different forecast at {layout=} {slot=} {t=} by {abs(wide[:, :9] - forecasts).max()}"
                    )
                yield {
                    "history": agent.history.copy(),
                    "commands": commands.copy(),
                    "probes": probes,
                    "forecasts": forecasts,
                    "probe_scores": probe_scores,
                    "actions": actions,
                    "returns": label(world, actions),
                    "wide_forecasts": wide,
                }
            else:
                noise = private.uniform(-1, 1, (n // 2, k - 9, motors)).repeat(2, axis=0)
                anchor = probe_scores.argmax(1)
                for case, weights in {"baseline": {}, **methods}.items():
                    if case == "baseline":
                        candidates = base
                        score = scores
                        reference = np.asarray(select)[anchor]
                    else:
                        added = proposer(case, weights, agent.history, commands, probes, forecasts, probe_scores, noise)
                        candidates = np.concatenate([probes, added], axis=1)
                        later = agent.forecast(added)[:, : k - 9, 1:]
                        score = policy.ranked(rank.rule, agent.history, np.concatenate([forecasts, later], axis=1))
                        reference = anchor
                    idx = score.argmax(1)
                    measured = label(world, candidates)
                    yield (
                        case,
                        {
                            "selected": measured[rows, idx],
                            "best": measured.max(1),
                            "predicted": score[rows, idx],
                            "predicted_gain": score[rows, idx] - score[rows, reference],
                            "gain": measured[rows, idx] - measured[rows, reference],
                            "motors": np.full(n, motors),
                            "layout": np.full(n, layout),
                            "family": np.full(n, slot),
                            "step": np.full(n, t),
                        },
                    )
            agent.actions, agent.menu, agent.fit, agent.first = saved
        action = base[rows, picked]
        observed, reported, _ = world.step(action)
        agent.observe(picked, observed, reported)
        commands[:, :-1] = commands[:, 1:]
        commands[:, -1] = action


def joined(rows):
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def path(init, split):
    return spec.CACHE / "datasets" / f"{init}-{split}.npz"


def config(init, split):
    n, stream = SPLITS[split]
    return {
        "seed": init,
        "rank": spec.rank(init)[1],
        "stream": stream,
        "worlds": n,
        "cuts": list(scenes.CUTS),
        "split": split,
        "version": 1,
    }


def collect(init, split, device, resume=False):
    import torch

    torch.set_num_threads(1)
    target = path(init, split)
    if resume and target.is_file() and target.with_suffix(".json").is_file():
        load(init, split)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    parts = {i: [] for i in (1, 2, 3)}
    with torch.inference_mode():
        for layout, slot in product(range(len(SHAPES)), range(len(worlds.FAMILIES))):
            parts[SHAPES[layout][1]].extend(simulate(init, split, layout, slot, device))
    arrays = {f"{m}/{k}": v for m, blocks in parts.items() for k, v in joined(blocks).items()}
    row = {
        "config": config(init, split),
        "sha256": generate.digest(arrays),
        "seconds": perf_counter() - start,
        "device": device,
    }
    with target.with_suffix(".part").open("wb") as file:
        np.savez(file, **arrays)
    target.with_suffix(".part").replace(target)
    target.with_suffix(".json").write_text(json.dumps(row, indent=2) + "\n")
    load(init, split)
    print(target, row["sha256"], round(row["seconds"], 2), "s", flush=True)


def load(init, split):
    target = path(init, split)
    metadata = json.loads(target.with_suffix(".json").read_text())
    with np.load(target, allow_pickle=False) as store:
        data = dict(store)
    if metadata["config"] != config(init, split) or generate.digest(data) != metadata["sha256"]:
        raise ValueError("Changed source or proposal data")
    blocks = []
    for m in (1, 2, 3):
        n = SPLITS[split][0] * len(scenes.CUTS) * len(worlds.FAMILIES) * sum(x[1] == m for x in SHAPES)
        block = {k: data[f"{m}/{k}"] for k in FIELDS}
        shapes = ((16, 8), (16, m), (9, m), (9, 4), (9,), (WIDTH, m), (WIDTH,), (WIDTH, 4))
        for k, shape in zip(FIELDS, shapes, strict=True):
            if block[k].shape != (n, *shape) or not np.isfinite(block[k]).all():
                raise ValueError(f"Invalid {k} in proposal dataset")
        if not np.array_equal(block["probes"], block["actions"][:, :9]) or np.any(np.abs(block["actions"]) > 1):
            raise ValueError("Invalid probe prefix or actions")
        blocks.append(block)
    return blocks


def evaluate(methods, init=1000, device="cuda", *, proposer=policy.extra):
    """Frozen Rank visits. All methods are measured on identical unmodified development states."""
    import torch

    if "baseline" in methods or init not in spec.PILOTS:
        raise ValueError("Use pilot seeds and leave the baseline intact")
    torch.set_num_threads(1)
    records = {k: [] for k in ("baseline", *methods)}
    with torch.inference_mode():
        for layout, slot in product(range(len(SHAPES)), range(len(worlds.FAMILIES))):
            for case, row in simulate(init, "dev", layout, slot, device, methods, proposer=proposer):
                records[case].append(row)
    result = {k: joined(v) for k, v in records.items()}
    for row in result.values():
        np.testing.assert_allclose(
            row["selected"] - row["gain"],
            result["baseline"]["selected"] - result["baseline"]["gain"],
            atol=1e-12,
            rtol=0,
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inits", nargs="+", type=int, default=[1000])
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=["pilot", "dev"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    for init in args.inits:
        for split in args.splits:
            collect(init, split, args.device, args.resume)
