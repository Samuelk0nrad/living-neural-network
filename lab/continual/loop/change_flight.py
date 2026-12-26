"""Generated flights with a hidden motor reversal and an unchanged physical twin."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from . import cold_scan

HZ = cold_scan.HZ
MODES = ("steady", "single", "double")
PROTOCOL = {
    "version": 1,
    "decision_ms": 40,
    "tick_ms": 20,
    "event": "Negate new commands on the first k sampled wires from packet at onward. Preserve pending signals.",
    "states": ["outside", "stable", "down", "relaunch"],
    "stable": "distance <0.4 m, vertical error <=0.2 m, speed <=0.5 m/s, tilt <=15 degrees",
    "hold": "50 consecutive stable ticks. Regain requires a prior unstable tick since the change in the same flight.",
    "late": "A full hold beginning at least 50 ticks after the switch, before first contact.",
}


def _ports(seed, batch):
    # A separate stream from torch's physical draws. Nested changes use the same first wire.
    return np.random.default_rng(seed).random((batch, 4)).argsort(1)[:, :2].copy()


def _measure(net, source, at, ports, modes):
    import torch

    from . import pulse

    env = pulse.replicate(source, net.groups)
    world = env.start()
    x, u = env.observe(world), env.u
    r = torch.zeros_like(env.elapsed)
    half, fee = torch.full_like(r, 0.5), torch.full_like(r, 0.25)
    ticks = []
    valid = []
    physical = env._tick

    def record(state, *args):
        after, value = physical(state, *args)
        p, v, q, _, rest, goal, _ = after
        d = p - goal
        inside = (
            (d.norm(dim=1) < 0.4)
            & (d[:, 2].abs() <= 0.2)
            & (v.norm(dim=1) <= 0.5)
            & (1 - 2 * q[:, 1:3].square().sum(1) >= math.cos(math.radians(15)))
        )
        code = torch.where(state[4][:, 0] > 0, 3, inside.byte())
        ticks.append(torch.where(rest[:, 0] > 0, 2, code))
        return after, value

    def roll(context, start, stop, sign):
        world, h, x, last_x, r, last_r, u = context
        for t in range(start, stop):
            h, out = net(h, x, x - last_x, r, r - last_r, u, env.noise[t - t % 2], half if t else env.elapsed, fee)
            u = net.motor(out)
            # Equivalent to apply_strength(..., "reverse"). Keep the driver's issued command
            # in memory and leave state[7] (the delayed signal) entirely untouched.
            world, score = env.step(world, u * sign, t)
            last_x, last_r = x, r
            x, r = env.observe(world, t + 1), env.feedback(score, t + 1)
            # Avoid a device synchronization on every packet.
            valid.append(torch.isfinite(u).all() & torch.isfinite(x).all() & torch.isfinite(r).all())
        return world, h, x, last_x, r, last_r, u

    # ColdLesson.step and Loop.forward both return new states. Branch once
    # without re-running the prefix or changing matrix shapes between twins.
    env._tick = record
    try:
        fork = roll((world, net.start(x, u), x, x, r, r, u), 0, at, 1)
        prefix = torch.stack(ticks, -1)
        wires = torch.as_tensor(ports, device=u.device).repeat(net.groups, 1)
        result = []
        for k in range(len(modes)):
            ticks.clear()
            sign = torch.ones_like(u).scatter_(1, wires[:, :k], -1)
            roll(fork, at, env.steps, sign)
            result.append(torch.cat((prefix, torch.stack(ticks, -1)), -1))
        if not torch.stack(valid).all():
            raise FloatingPointError("Nonfinite flight")
        return torch.stack(result, 1).unflatten(0, (net.groups, -1)).transpose(1, 2).cpu().numpy()
    finally:
        del env._tick


def _check(meta):
    if (
        not isinstance(meta, dict)
        or any(meta.get(k) != v for k, v in PROTOCOL.items())
        or any(type(meta.get(k)) is not int or meta[k] <= 0 for k in ("batch", "pack", "at", "seconds"))
        or type(meta.get("seed")) is not int
        or not 0 <= meta["seed"] < 2**64
        or not 25 <= meta["at"] <= 25 * (meta["seconds"] - 2)
        or meta.get("channels") not in ([12], [38], [12, 38])
        or meta.get("modes") not in (list(MODES[:2]), list(MODES))
        or meta.get("device") not in ("cpu", "cuda")
        or not isinstance(meta.get("torch"), str)
        or not isinstance(meta.get("models"), list)
        or not meta["models"]
        or any(not isinstance(s, str) or not s.strip() for s in meta["models"])
        or len(set(meta["models"])) != len(meta["models"])
        or not isinstance(meta.get("weights"), list)
        or len(meta["weights"]) != len(meta["models"])
        or any(not isinstance(s, str) or not re.fullmatch("[a-f0-9]{64}", s) for s in meta["weights"])
    ):
        raise ValueError("Invalid change-flight panel")


def score(models, *, seed=6015300, batch=32, seconds=8, at=75, channels=(12,), pair=False, pack=1, device="cpu"):
    """Use a zero-based 40 ms packet index for at and total duration in seconds."""
    import torch

    from .pulse import Packed

    modes = MODES if pair else MODES[:2]
    meta = dict(
        PROTOCOL,
        seed=seed,
        batch=batch,
        seconds=seconds,
        at=at,
        channels=list(channels),
        modes=list(modes),
        models=list(models),
        pack=pack,
        device=device,
        torch=str(torch.__version__),
        weights=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in models.values()],
    )
    _check(meta)
    ports = _ports(seed, batch)
    trace = np.empty((len(models), len(channels), len(modes), batch, seconds * HZ), np.uint8)
    lag = None
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        for j, width in enumerate(channels):
            source = cold_scan._make(seed, batch, seconds * 25, width, device)
            delayed = (source.lag[:, 0] > 0).cpu().numpy()
            if lag is not None and not np.array_equal(lag, delayed):
                raise ValueError("Unpaired launch delays")
            lag = delayed
            for i in range(0, len(models), pack):
                paths = list(models.values())[i : i + pack]
                net = Packed([cold_scan._loop(p) for p in paths]).to(device).eval()
                trace[i : i + pack, j] = _measure(net, source, at, ports, modes)
    return {"panel": np.array(json.dumps(meta, sort_keys=True)), "ports": ports, "lag": lag, "trace": trace}


def validate(data):
    if set(data) != {"panel", "ports", "lag", "trace"}:
        raise ValueError("Unexpected change-flight archive")
    m = json.loads(str(data["panel"]))
    _check(m)
    y, lag, ports = data["trace"], data["lag"], data["ports"]
    n, t = m["batch"], m["at"] * 2
    shape = (len(m["models"]), len(m["channels"]), len(m["modes"]), n, m["seconds"] * HZ)
    if (
        y.shape != shape
        or y.dtype != np.uint8
        or (y > 3).any()
        or lag.shape != (n,)
        or lag.dtype != bool
        or ports.dtype != np.int64
        or not np.array_equal(ports, _ports(m["seed"], n))
        or (y[..., :t] != y[:, :, :1, :, :t]).any()
        or (y[..., lag, t : t + 2] != y[:, :, :1, lag, t : t + 2]).any()
    ):
        raise ValueError("Invalid or unpaired flight trace")
    down = y == 2
    was_down = np.zeros_like(down)
    was_down[..., 1:] = down[..., :-1]
    hits = down & ~was_down
    if (
        not np.array_equal(y == 3, was_down & ~down)
        or (y[..., :HZ] == 3).any()
        or not np.array_equal(y[..., HZ:] == 3, hits[..., :-HZ])
    ):
        raise ValueError("Incorrect downtime or relaunch")
    return m


def _row(y, flags, t):
    n = len(y)
    post = y[:, t:]
    first = ~np.maximum.accumulate(post == 2, axis=1)
    inside = (post == 1) & first
    clock = np.arange(1, post.shape[1] + 1)

    def hold(mask):
        return clock - np.maximum.accumulate(np.where(mask, 0, clock), axis=1) >= HZ

    def mean(a):
        return float(a.mean()) if len(a) else None

    def count(a):
        return int(a.sum())

    def latency(mask):
        return mean((mask[mask.any(1)].argmax(1) + 1) / HZ)

    hit = ~first[:, -1]
    late = hold(inside) & (clock >= 2 * HZ)
    regain = hold(inside) & np.maximum.accumulate(~inside, axis=1)
    after = hold((post == 1) & ~first)
    prior = (y[:, t - HZ : t] == 1).all(1)
    lost = prior & ~inside.all(1)
    stable = inside.sum(1) / HZ
    duration = np.minimum(first.sum(1) + 1, len(clock)) / HZ
    row = {
        "n": n,
        "contact": count(hit),
        "stable_s": mean(stable),
        "first_s": mean(duration),
        "late_hold": count(late.any(1)),
        "final_hold": count(inside[:, -HZ:].all(1)),
        "prior_hold": count(prior),
        "prior_lost": count(lost),
        "prior_regained": count(lost & regain.any(1)),
        "regained": count(regain.any(1)),
        "regain_s": latency(regain),
        "relaunched": count((post == 3).any(1)),
        "relaunch_hold": count(after.any(1)),
        "relaunch_hold_s": latency(after),
    }
    if flags is not None:
        old, s, d, h = flags
        row.update(
            added=count(hit & ~old),
            avoided=count(~hit & old),
            delta_stable_s=mean(stable - s),
            delta_first_s=mean(duration - d),
            gained_hold=count(late.any(1) & ~h),
            lost_hold=count(h & ~late.any(1)),
        )
    return row, (hit, stable, duration, late.any(1))


def summary(data):
    m = validate(data)
    t = m["at"] * 2
    trace, lag = data["trace"], data["lag"]
    for i, name in enumerate(m["models"]):
        for j, width in enumerate(m["channels"]):
            lives = trace[i, j]
            clear = (lives[0, :, :t] != 2).all(1)
            for ms, mask in ((None, np.ones_like(lag)), (0, ~lag), (40, lag)):
                rows = mask & clear
                out = {
                    "name": name,
                    "channels": width,
                    "lag_ms": ms,
                    "launches": int(mask.sum()),
                    "survived": int(rows.sum()),
                }
                ref = None
                for mode, branch in zip(m["modes"], lives, strict=True):
                    out[mode], flags = _row(branch[rows], ref, t)
                    if mode == "steady":
                        ref = flags
                yield out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("paths", nargs="*", metavar="CHECKPOINT")
    parser.add_argument("--weight", action="append", default=[], metavar="NAME=CHECKPOINT")
    parser.add_argument("--seed", type=int, default=6015300)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--at", type=int, default=75, help="first changed 40 ms packet, zero-based")
    parser.add_argument("--channels", type=int, nargs="+", default=[12])
    parser.add_argument("--pair", action="store_true", help="also reverse two wires simultaneously")
    parser.add_argument("--pack", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--replay", action="store_true")
    a = parser.parse_args()
    pairs = [p.split("=", 1) if "=" in p else (Path(p).stem, p) for p in a.paths + a.weight]
    if len(dict(pairs)) != len(pairs) or (a.replay and not pairs):
        parser.error("Use distinct checkpoint names and supply the original weights for replay")
    if pairs:
        import torch

        if a.replay != a.out.is_file():
            parser.error("Choose a fresh output or replay an existing panel")
        torch.set_num_threads(1)
        options = ("seed", "batch", "seconds", "at", "channels", "pack", "device")
        args = {k: getattr(a, k) for k in options}
        args["pair"] = a.pair
        if a.replay:
            with np.load(a.out, allow_pickle=False) as old:
                meta = validate(old)
                args = {k: meta[k] for k in options}
                args["pair"] = "double" in meta["modes"]
        data = score(dict(pairs), **args)
        validate(data)
        if a.replay:
            with np.load(a.out, allow_pickle=False) as old:
                if set(old) != set(data) or any(not np.array_equal(old[k], v) for k, v in data.items()):
                    raise ValueError("Different change-flight panel on replay")
        else:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with a.out.open("xb") as f:
                np.savez_compressed(f, **data)
    with np.load(a.out, allow_pickle=False) as data:
        for row in summary(data):
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
