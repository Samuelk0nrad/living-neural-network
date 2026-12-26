"""Fast paired student screens on generated flights. Use native trials for confirmation."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from . import policy

HZ = 50
CHANNELS = (12, 38)
METRICS = ("reward", "before", "stable", "streak", "power", "different", "early_power", "early_different")


def _make(seed, batch, steps, channels, device):
    import torch

    from .cold_lesson import ColdLesson

    # Draw once on CPU so a change of scoring hardware cannot change a body.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        source = ColdLesson(batch, steps, channels, 4, "cpu")
    for k, x in vars(source).items():
        if isinstance(x, torch.Tensor):
            setattr(source, k, x.to(device))
    return source


def _loop(path):
    import torch

    from .cell import Loop

    model, _ = policy.load(path)
    net = Loop(model.width, attention=model.attention, change=model.change, time_feature=model.time_feature)
    state = {k: torch.from_numpy(x.copy()) for k, x in zip(net.state_dict(), model.arrays, strict=True)}
    net.load_state_dict(state)
    return net


def _measure(net, seed, batch, steps, channels, tied, device):
    import torch

    from . import pulse

    source = _make(seed, batch, steps, channels, device)
    source_info = torch.stack((source.flip.amin(1) != source.flip.amax(1), source.lag[:, 0] > 0), 1)
    env = pulse.replicate(source, net.groups)
    world = env.start()
    x = last_x = env.observe(world)
    r = last_r = torch.zeros_like(env.elapsed)
    u = env.u
    h = net.start(x, u)
    fee, half = torch.full_like(r, 0.25), torch.full_like(r, 0.5)
    physical = env._tick
    clear, inside, commands, rewards = [], [], [], []

    def record(*args):
        state, value = physical(*args)
        p, v, q, _, rest, goal, _ = state
        diff = p - goal
        clear.append(rest[:, 0] == 0)
        inside.append(
            (diff.norm(dim=1) < 0.4)
            & (diff[:, 2].abs() <= 0.2)
            & (v.norm(dim=1) <= 0.5)
            & (1 - 2 * q[:, 1:3].square().sum(1) >= math.cos(math.radians(15)))
        )
        return state, value

    env._tick = record
    try:
        for t in range(steps):
            h, out = net(h, x, x - last_x, r, r - last_r, u, env.noise[t - t % 2], half if t else env.elapsed, fee)
            u = net.motor(out)
            if tied:
                u = u.mean(1, keepdim=True).expand_as(u)
            commands.append(u)
            world, score = env.step(world, u, t)
            rewards.append(score[:, 0])
            last_x, last_r = x, r
            x, r = env.observe(world, t + 1), env.feedback(score, t + 1)
    finally:
        del env._tick

    # A reset never restores credit toward the first flight. Skip the first second
    # only for stability, and keep it when measuring contact-free time.
    live = torch.stack(clear).int().cumprod(0)
    stable = (live.bool() & torch.stack(inside))[HZ:]
    index = torch.arange(1, len(stable) + 1, device=device)[:, None]
    streak = (index - torch.where(stable, 0, index).cummax(0).values).amax(0)
    commands = torch.stack(commands)
    active = live[1::2]
    energy = commands.square().mean(-1) * active
    diff = (commands - commands.mean(-1, keepdim=True)).square().mean(-1) * active
    values = torch.stack(
        (
            torch.stack(rewards).mean(0),
            live.sum(0),
            stable.sum(0),
            streak,
            energy.sum(0),
            diff.sum(0),
            energy[:25].sum(0),
            diff[:25].sum(0),
        ),
        -1,
    )
    return values.unflatten(0, (net.groups, batch)).cpu().numpy(), source_info.cpu().numpy()


def score(models, *, seed=2530000, batch=32, seconds=5, channels=CHANNELS, tied=True, device="cpu", pack=4):
    import torch

    from .pulse import Packed

    if (
        not models
        or batch < 1
        or seed < 0
        or seconds not in (5, 20)
        or pack < 1
        or tuple(channels) not in ((12,), (38,), CHANNELS)
    ):
        raise ValueError("Invalid generated launch panel")
    meta = {
        "seed": seed,
        "batch": batch,
        "seconds": seconds,
        "channels": list(channels),
        "modes": ["own", "tied"] if tied else ["own"],
        "metrics": list(METRICS),
        "device": device,
        "pack": pack,
        "torch": str(torch.__version__),
        "models": list(models),
        "weights": [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in models.values()],
    }
    raw = np.empty((len(models), len(channels), len(meta["modes"]), batch, len(METRICS)), np.float32)
    info = None
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        for start in range(0, len(models), pack):
            paths = list(models.values())[start : start + pack]
            net = Packed([_loop(p) for p in paths]).to(device).eval()
            for j, width in enumerate(channels):
                for k, mode in enumerate(meta["modes"]):
                    samples, flags = _measure(net, seed, batch, 25 * seconds, width, mode == "tied", device)
                    if info is not None and not np.array_equal(flags, info):
                        raise ValueError("Unpaired generated launches")
                    info = flags
                    raw[start : start + len(paths), j, k] = samples
    return {"panel": np.array(json.dumps(meta, sort_keys=True)), "values": raw, "wiring": info}


def validate(data):
    if set(data) != {"panel", "values", "wiring"}:
        raise ValueError("Unexpected launch archive")
    meta = json.loads(str(data["panel"]))
    rows = data["values"]
    names = meta["models"]
    hashes = meta["weights"]
    if (
        not names
        or not all(isinstance(s, str) and re.fullmatch(r"[a-z0-9_-]+", s) for s in names)
        or len(set(names)) != len(names)
        or len(names) != len(hashes)
        or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
        or meta["metrics"] != list(METRICS)
        or meta["modes"] not in (["own"], ["own", "tied"])
        or meta["channels"] not in ([12], [38], [12, 38])
        or meta["seconds"] not in (5, 20)
        or not all(type(meta[k]) is int and meta[k] > 0 for k in ("batch", "pack"))
        or type(meta["seed"]) is not int
        or meta["seed"] < 0
    ):
        raise ValueError("Invalid screening protocol")
    if (
        rows.shape != (len(names), len(meta["channels"]), len(meta["modes"]), meta["batch"], len(METRICS))
        or rows.dtype != np.float32
        or not np.isfinite(rows).all()
        or data["wiring"].shape != (meta["batch"], 2)
        or data["wiring"].dtype != bool
    ):
        raise ValueError("Invalid panel axes")
    ticks = meta["seconds"] * HZ
    r, n, s, longest, p, d, e, de = np.moveaxis(rows, -1, 0)
    if (
        np.any(abs(r) > 1.00001)
        or np.any(rows[..., 1:] < 0)
        or np.any(rows[..., 1:4] % 1)
        or np.any(n > ticks)
        or np.any(s > np.maximum(n - HZ, 0))
        or np.any(longest > s)
        or np.any((longest == 0) != (s == 0))
        or np.any(p > n // 2 + 1e-4)
        or np.any(e > 25 + 1e-4)
        or np.any(p - e > np.maximum(0, n // 2 - 25) + 1e-4)
        or np.any(d - de > p - e + 1e-4)
        or np.any(d > p + 1e-4)
        or np.any(de > e + 1e-4)
        or np.any(e > p + 1e-4)
        or np.any(de > d + 1e-4)
        or (d.shape[2] > 1 and np.any(d[:, :, 1] > 1e-6))
    ):
        raise ValueError("Invalid first flight or command energy")
    return meta


def summary(data):
    meta = validate(data)
    ticks = meta["seconds"] * HZ
    for i, name in enumerate(meta["models"]):
        for j, width in enumerate(meta["channels"]):
            for k, mode in enumerate(meta["modes"]):
                reward, n, s, streak, p, d, e, de = data["values"][i, j, k].astype(float).T

                def ratio(a, b):
                    return float(a.sum() / b.sum()) if b.sum() else None

                yield {
                    "name": name,
                    "channels": width,
                    "mode": mode,
                    "lives": len(n),
                    "first_s": np.minimum(n + 1, ticks).mean() / HZ,
                    "reward": reward.mean(),
                    "clear2": int((n >= 2 * HZ).sum()),
                    "clear5": int((n >= 5 * HZ).sum()),
                    "clear": int((n >= ticks).sum()),
                    "stable_s": s.mean() / HZ,
                    "streak_s": streak.mean() / HZ,
                    "sustained": int((s == ticks - HZ).sum()),
                    "differential": ratio(d, p),
                    "early": ratio(de, e),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weight", action="append", default=[], metavar="NAME=CHECKPOINT")
    parser.add_argument("--seconds", choices=(5, 20), type=int, default=5)
    parser.add_argument("--pack", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2530000)
    parser.add_argument("--channels", type=int, nargs="+", default=CHANNELS)
    parser.add_argument("--own", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--replay", action="store_true")
    a = parser.parse_args()
    if a.weight:
        if a.replay != a.out.is_file():
            parser.error("Choose a fresh output or replay an existing panel")
        pairs = [v.split("=", 1) for v in a.weight]
        if any(len(pair) != 2 for pair in pairs) or len(dict(pairs)) != len(pairs):
            parser.error("Expected distinct NAME=CHECKPOINT entries")
        import torch

        torch.set_num_threads(1)
        result = score(
            dict(pairs),
            seed=a.seed,
            batch=a.batch,
            seconds=a.seconds,
            channels=a.channels,
            tied=not a.own,
            device=a.device,
            pack=a.pack,
        )
        validate(result)
        if a.replay:
            with np.load(a.out, allow_pickle=False) as old:
                if set(old) != set(result) or not all(np.array_equal(v, old[k]) for k, v in result.items()):
                    raise ValueError("Different generated launches")
        else:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with a.out.open("xb") as f:
                np.savez_compressed(f, **result)
    elif a.replay:
        parser.error("Replay requires the original checkpoints")
    with np.load(a.out, allow_pickle=False) as data:
        for entry in summary(data):
            print(json.dumps(entry, allow_nan=False))


if __name__ == "__main__":
    main()
