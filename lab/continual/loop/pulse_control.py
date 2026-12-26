"""Paired, fixed-rate control on fresh local worlds, with one zero-command reference."""

import math
from collections import defaultdict
from operator import index

import torch

from . import pulse
from .pulse import Lesson, Packed, Shape

REWARDS = ("mean", "first", "last")
METRICS = REWARDS + ("power", "first_power", "last_power", "roughness", "first_roughness", "last_roughness")


def _measure(net, source, steps):
    # The final block of lives shares the same exogenous draws, but has its own
    # physical state and queue. It never enters the packed controller.
    env = pulse.replicate(source, net.groups + 1)
    n = net.groups * len(source.u)
    zero = torch.zeros_like(source.u)
    world = env.start()
    x = env.observe(world)[:n]
    r = torch.zeros_like(env.elapsed[:n])
    last_x, last_r, u = x, r, env.u[:n]
    h = net.start(x.to(net.mix_weight), u.to(net.mix_weight))
    fee, half = torch.full_like(r, 0.25), torch.full_like(r, 0.5)
    rewards, commands = [], []
    for t in range(steps):
        noise = env.noise[t - t % 2, :n]
        packet = x, x - last_x, r, r - last_r, u, noise, half if t else env.elapsed[:n], fee
        h, out = net(h, *(v.to(net.mix_weight) for v in packet))
        # Keep the physical integrator at its native precision.
        command = torch.cat((net.motor(out).to(u), zero))
        world, result = env.step(world, command, t)
        commands.append(command)
        rewards.append(result.squeeze(-1))
        last_x, last_r, u = x, r, command[:n]
        x, r = env.observe(world, t + 1)[:n], env.feedback(result, t + 1)[:n]

    def windows(values):
        q = steps // 4
        values = values.double()
        return torch.stack((values.mean(0), values[:q].mean(0), values[-q:].mean(0)), -1)

    actions = torch.stack(commands)
    changes = torch.diff(actions, dim=0, prepend=env.u[None])
    scores = (torch.stack(rewards), actions.square().mean(-1), changes.square().mean(-1))
    return torch.cat([windows(v) for v in scores], -1).unflatten(0, (net.groups + 1, -1))


def _number(value):
    return value if math.isfinite(value) else None


def _summary(rows):
    means = rows.mean(0).tolist()
    return {
        "starts": len(rows),
        "finite": all(map(math.isfinite, means)),
        **dict(zip(METRICS, map(_number, means), strict=True)),
    }


def _raw(rows, keys=METRICS):
    columns = rows[:, : len(keys)].T.tolist()
    return {name: list(map(_number, values)) for name, values in zip(keys, columns, strict=True)}


@torch.no_grad()
def evaluate(
    net: Packed,
    lessons: tuple[Lesson, ...],
    *,
    shapes: tuple[Shape, ...],
    batch=64,
    steps=96,
    seed=2310000,
    raw=False,
) -> dict:
    """Evaluate the actual 40 ms policy, without auxiliary queries or training.

    Raw columns align across lessons and the reference in shape order, with
    batch consecutive starts per shape. Each start contributes equal weight.
    """
    batch, steps, seed = map(index, (batch, steps, seed))
    shapes, lessons = tuple(shapes), tuple(lessons)
    if not shapes or batch < 1 or steps < 4:
        raise ValueError("Expected shapes, a positive batch and at least four steps")
    if len(lessons) != net.groups or len({lesson.name for lesson in lessons}) != net.groups:
        raise ValueError("Each packed network needs a uniquely named lesson")
    device = net.mix_weight.device
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        parts = [_measure(net, pulse.generate(s, batch, steps, device), steps) for s in shapes]
        rows = torch.cat(parts, dim=1).cpu()

    families = defaultdict(list)
    for shape, part in zip(shapes, rows.split(batch, dim=1), strict=True):
        families[shape.family].append(part)
    groups = {name: torch.cat(parts, dim=1) for name, parts in families.items()}

    def by_lesson(data, score):
        return {lesson.name: score(row) for lesson, row in zip(lessons, data[:-1], strict=True)}

    result = {
        "protocol": {
            "seed": seed,
            "device": str(device),
            "dtype": str(net.mix_weight.dtype),
            "batch": batch,
            "steps": steps,
            "step_ms": 40,
            "quarter": steps // 4,
            "shapes": [{"family": s.family, "sensors": int(s.sensors), "motors": int(s.motors)} for s in shapes],
            "pooling": "equal weight per start, in shape order then batch order",
            "reward": "mean physical reward over the whole life, first quarter and last quarter",
            "power": "mean squared command across motors and steps",
            "roughness": "mean squared change from the previous command, starting from zero",
            "no_action": "zero commands from the same starts with the same exogenous draws",
        },
        "by_family": {name: by_lesson(data, _summary) for name, data in groups.items()},
        "by_lesson": by_lesson(rows, _summary),
        "no_action": {
            "overall": _summary(rows[-1]),
            "by_family": {name: _summary(data[-1]) for name, data in groups.items()},
        },
    }
    if raw:
        # Omit the reference's identically zero power and roughness columns.
        result["raw"] = {"by_lesson": by_lesson(rows, _raw), "no_action": _raw(rows[-1], REWARDS)}
    return result
