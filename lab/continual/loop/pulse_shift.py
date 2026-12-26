"""Paired physical reward after an unannounced change in a fresh local life."""

from operator import index

import torch

from . import pulse
from .actuator_lesson import apply_strength
from .sensor_lesson import apply_sensor

CHANGES = ("sensor_swap", "sensor_reverse", "sensor_gain", "actuator_swap", "actuator_reverse", "actuator_strength")
SIDES = ("changed", "steady", "delta")
WINDOWS = ("pre", "first", "next", "late")


def _play(net, pair, at):
    # Replicate only after drawing the affected ports. Each controller gets
    # its own changed and steady trajectories in consecutive blocks.
    env = pulse.replicate(pair, net.groups)
    world = env.start()
    x, r, u = env.observe(world), torch.zeros_like(env.elapsed), env.u
    last_x, last_r = x, r

    def twins(value):
        return tuple(v.flatten(0, 1) for v in value.unflatten(0, (net.groups, 2, -1)).unbind(1))

    h = [net.start(a.to(net.mix_weight), b.to(net.mix_weight)) for a, b in zip(twins(x), twins(u), strict=True)]
    half, fee = torch.full_like(r, 0.5), torch.full_like(r, 0.25)
    rewards = []
    for t in range(len(env.commands)):
        noise = env.noise[t - t % 2]
        packet = x, x - last_x, r, r - last_r, u, noise, half if t else env.elapsed, fee
        # Matching rows in separate calls avoid CPU matrix-kernel tail
        # rounding that can diverge into different actions before the change.
        commands = []
        for i, side in enumerate(zip(*map(twins, packet), strict=True)):
            h[i], out = net(h[i], *(v.to(net.mix_weight) for v in side))
            commands.append(net.motor(out).to(u).unflatten(0, (net.groups, -1)))
        command = torch.stack(commands, 1).flatten(0, 2)
        if not torch.isfinite(command).all():
            raise FloatingPointError(f"Nonfinite command at step {t}")
        world, result = env.step(world, command, t)
        if t < at:
            for value in (x, command, result):
                if not torch.equal(*twins(value)):
                    raise ValueError(f"Twin trajectories differ before the switch at step {t}")
        rewards.append(result[:, 0])
        last_x, last_r, u = x, r, command
        x, r = env.observe(world, t + 1), env.feedback(result, t + 1)

    scores = torch.stack(rewards).unflatten(1, (net.groups, 2, -1)).double()
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite reward in a paired life")
    return scores


@torch.no_grad()
def evaluate(
    net: pulse.Packed,
    lessons: tuple[pulse.Lesson, ...],
    *,
    shapes: tuple[pulse.Shape, ...],
    seed: int,
    batch=16,
    steps=64,
    at=16,
    changes=CHANGES,
) -> dict:
    """Run fixed 40 ms decisions on held-out draws shared across all comparisons.

    raw[change][lesson.name][side][window] lists per-life mean physical
    rewards in shape order, then batch order. Delta is changed minus steady.
    Steady retains the world's ordinary events. Each change swaps two
    random ports, negates one, or scales one by 0.25. It starts before
    observation or transmission at zero-based index at. The next 10, 20
    and remaining commands measure 400 ms, 800 ms and late behavior.
    Window endpoints are exclusive. Use a fresh seed for replication.
    """
    seed, batch, steps, at = map(index, (seed, batch, steps, at))
    shapes, lessons, changes = tuple(shapes), tuple(lessons), tuple(changes)
    if net.mix_weight.device.type != "cpu":
        raise ValueError("This local evaluation expects CPU controllers")
    if not shapes or batch < 1 or at < 1 or at + 30 >= steps:
        raise ValueError("Expected shapes, a positive batch and four nonempty windows")
    if len(lessons) != net.groups or len({lesson.name for lesson in lessons}) != net.groups:
        raise ValueError("Each packed controller needs one uniquely named lesson")
    if not changes or len(set(changes)) != len(changes) or not set(changes) <= set(CHANGES):
        raise ValueError("Expected distinct known changes")
    if "sensor_swap" in changes and any(s.sensors < 2 for s in shapes):
        raise ValueError("A sensor swap needs two readings")
    if "actuator_swap" in changes and any(s.motors < 2 for s in shapes):
        raise ValueError("An actuator swap needs two motors")

    edges = [0, at, at + 10, at + 30, steps]
    windows = {key: edges[i : i + 2] for i, key in enumerate(WINDOWS)}
    with torch.random.fork_rng(devices=[]):
        # Match pulse_control's physical draws. Then use an independent
        # stream per shape, replayed for every change to match affected ports.
        torch.random.default_generator.manual_seed(seed)
        sources = [pulse.generate(shape, batch, steps, "cpu") for shape in shapes]
        port_seeds = torch.randint(2**53, (len(shapes),)).tolist()  # Exact integers for JSON readers.

    parts = {change: [] for change in changes}
    for source, port_seed in zip(sources, port_seeds, strict=True):
        steady = None
        for change in changes:
            category, kind = change.split("_")
            apply = apply_sensor if category == "sensor" else apply_strength
            pair = apply(source, kind, at=at, paired=True, generator=torch.Generator().manual_seed(port_seed))
            rewards = _play(net, pair, at)
            if steady is not None and not torch.equal(steady, rewards[:, :, 1]):
                raise ValueError(f"Unchanged trajectories differ across changes for {change}")
            steady = rewards[:, :, 1]
            means = torch.stack([rewards[a:b].mean(0) for a, b in windows.values()], dim=2)
            changed, control = means.unbind(1)
            parts[change].append(torch.stack((changed, control, changed - control), dim=1))

    raw = {}
    for change, blocks in parts.items():
        rows = torch.cat(blocks, dim=-1).tolist()
        raw[change] = {
            lesson.name: {side: dict(zip(WINDOWS, data, strict=True)) for side, data in zip(SIDES, row, strict=True)}
            for lesson, row in zip(lessons, rows, strict=True)
        }
    return {
        "protocol": {
            "seed": seed,
            "port_seeds": port_seeds,
            "shapes": [{"family": s.family, "sensors": int(s.sensors), "motors": int(s.motors)} for s in shapes],
            "batch": batch,
            "steps": steps,
            "step_ms": 40,
            "at": at,
            "windows": windows,
            "changes": list(changes),
            "dtype": str(net.mix_weight.dtype),
            "reward": "Mean per step, delta = changed minus steady. Shape order then batch order.",
        },
        "raw": raw,
    }
