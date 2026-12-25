"""On fresh practice worlds, can the network tell the consequences of its own commands apart?"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from . import archive, effects, exercises, interference, joint, policy, slopes

ROOT = interference.ROOT
FILE = ROOT / "practice.npz"
PILOTS = tuple(dict.fromkeys((*slopes.MODELS, *joint.MODELS, *joint.MEMORY_MODELS, *joint.ORDER_MODELS)))
CFG = effects.schedule("later_effect")
LAYOUTS = CFG.shapes()
STARTS = tuple(range(745100, 745100 + len(LAYOUTS)))
CHECKS = tuple(range(0, CFG.steps, 8))
FIELDS = ("reward", "sensor", "stationary", "forecast", "trace")


def measure(task):
    """Repeat each query on the exact input history of the common W driver or the acting reader."""
    import torch

    from .effect_learning import continuations, forecast

    actor_path, path, layout, seed = task
    actor = interference.network(actor_path)
    reader = actor if path == actor_path else interference.network(path)
    mode = policy.load(path)[0].query
    env, price, alternatives = interference.draw(CFG, layout, seed)
    # Add a sixth random command, matching the native comparison. Drawing
    # after the full training tape leaves the other five unchanged.
    extra = torch.rand(len(CHECKS), 1, *env.u.shape) * 2 - 1
    alternatives = torch.cat((alternatives, extra), 1)
    world, u = env.start(), env.u
    previous = env.observe(world)
    h = actor.start(previous, u)
    z = h
    r = last = torch.zeros_like(price)
    rewards, errors, baselines, predictions, outcomes = [], [], [], [], []
    with torch.no_grad():
        for i in range(CFG.steps):
            x = env.observe(world, i)
            noise = env.noise[i - i % 2]
            packet = x, x - previous, r, r - last, u, noise, env.since(i), price
            h, y = actor(h, *packet)
            z = h if reader is actor else reader(z, *packet)[0]
            u = actor.motor(y)
            if i in CHECKS:
                commands = torch.cat((u[None], alternatives[i // 8]))

                def query(command, z=z, x=x, r=r, noise=noise):
                    return forecast(reader, z, x, r, command, noise, price, mode)

                outputs = torch.vmap(query)(commands)
                predicted = outputs[..., 2].mean((2, 3)).T / 5
                dx = outputs[0, ..., 1].mean(2) / 5
                trace, change = continuations(actor, env, world, i, h, x, r, price, commands)
                errors.append((dx - change[0]).abs().mean(-1))
                baselines.append(change[0].abs().mean(-1))
                predictions.append(predicted)
                outcomes.append(trace[..., 0].permute(2, 0, 1))
            world, score = env.step(world, u, i)
            rewards.append(score[:, 0])
            previous, last, r = x, r, env.feedback(score, i + 1)
    values = tuple(torch.stack(t, 1).numpy() for t in (rewards, errors, baselines, predictions, outcomes))
    # vmap and the physical one-command path may use different float32 kernels.
    physical = values[0].reshape(CFG.batch, len(CHECKS), 8)[..., :4]
    np.testing.assert_allclose(values[-1][..., 0, :], physical, rtol=0, atol=3e-6)
    return values


def metadata(paths, starts=STARTS):
    if not paths or len(starts) != len(LAYOUTS) or len(set(starts)) != len(starts):
        raise ValueError("Provide a reference policy and one distinct draw per layout")
    return {
        "models": tuple(paths),
        "sources": [archive.digest(p) for p in paths.values()],
        "layouts": LAYOUTS,
        "seeds": starts,
        "checks": CHECKS,
        "actors": ("own", next(iter(paths))),
    }


def collect(paths, jobs, starts=STARTS):
    data = metadata(paths, starts)
    parent = next(iter(paths.values()))
    tasks = [
        (parent if fixed else p, p, layout, seed)
        for fixed, p in product((False, True), paths.values())
        for layout, seed in zip(LAYOUTS, starts, strict=True)
    ]
    with ProcessPoolExecutor(jobs) as pool:
        results = list(pool.map(measure, tasks))
    for k, group in zip(FIELDS, zip(*results, strict=True), strict=True):
        values = np.stack(group)
        data[k] = values.reshape(2, len(paths), len(LAYOUTS), *values.shape[1:])
    data = {k: np.asarray(v) for k, v in data.items()}
    validate(data, paths, starts)
    return data


def validate(data, paths, starts=STARTS):
    expected = metadata(paths, starts)
    if set(data) != set(expected) | set(FIELDS) or any(not np.array_equal(data[k], v) for k, v in expected.items()):
        raise ValueError("Check practice world seeds and models")
    for field in FIELDS:
        values = data[field]
        trailing = {"forecast": (effects.ACTIONS,), "trace": (effects.ACTIONS, 4)}.get(field, ())
        n = CFG.steps if field == "reward" else len(CHECKS)
        if (
            values.shape != (2, len(paths), len(LAYOUTS), CFG.batch, n, *trailing)
            or values.dtype != np.float32
            or not np.isfinite(values).all()
            or not np.array_equal(values[0, 0], values[1, 0])
        ):
            raise ValueError(f"Bad practice array {field}")
        if field in ("reward", "stationary", "trace") and (values[1] != values[1, :1]).any():
            raise ValueError("The fixed W visits must be identical across readers")
    if any((data[k] < 0).any() for k in ("sensor", "stationary")) or any(
        (abs(data[k]) > 1.00001).any() for k in ("reward", "trace")
    ):
        raise ValueError("Invalid error or physical return")
    actual = data["reward"].reshape(*data["reward"].shape[:-1], len(CHECKS), 8)[..., :4]
    np.testing.assert_allclose(actual, data["trace"][..., 0, :], rtol=0, atol=3e-6)


def summary(data, paths, starts=STARTS):
    validate(data, paths, starts)
    result = {k: {} for k in paths}
    for j, key in enumerate(paths):
        for i, actor in enumerate(("own", "common")):
            forecast = data["forecast"][i, j].astype(float)
            trace = data["trace"][i, j].astype(float)
            stats = {k: float(data[k][i, j].mean(dtype=float)) for k in FIELDS[:3]}

            def order(pred, score):
                # Only outcome differences matter. No probability estimate is supplied.
                x = effects.metrics(np.zeros((*pred.shape[:-1], 1)), pred, score)
                return {k: x[k] for k in ("ordering", "alternatives", "choice", "mae", "without", "effect")}

            for ms in effects.TIMES:
                stats[str(ms)] = order(forecast, trace[..., : ms // 40].mean(-1))
            for age, sl in (("first", slice(0, 1)), ("later", slice(1, None))):
                stats[age] = order(forecast[:, :, sl], trace[:, :, sl].mean(-1))
            result[key][actor] = stats
    return result


def files(root=ROOT, keys=PILOTS):
    return {k: exercises.checkpoint(k, root) for k in keys}


def read(path=FILE):
    with np.load(path, allow_pickle=False) as raw:
        return summary(dict(raw), files())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--keys", nargs="+", choices=PILOTS, default=PILOTS)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    if a.keys[0] != "w3072" or len(set(a.keys)) != len(a.keys):
        p.error("Put the W parent first, followed by distinct readers")
    if a.out is None and not a.replay:
        raise ValueError("Provide --out or --replay")
    paths = files(a.root, a.keys)
    result = collect(paths, a.jobs)
    if a.replay:
        with np.load(a.out or FILE, allow_pickle=False) as saved:
            validate(dict(saved), paths)
            for k in FIELDS:
                np.testing.assert_allclose(result[k], saved[k], rtol=0, atol=1e-8, equal_nan=False)
        print("Verified practice measurements", len(paths))
    else:
        if a.out.exists():
            raise ValueError("Use --replay to verify the existing table")
        archive.output(a.out, **result)
