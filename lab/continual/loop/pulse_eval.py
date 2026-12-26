"""Matched, open-loop tests of the sensor forecasts of packed Loop networks."""

import math
from collections import defaultdict
from operator import index

import torch

from . import pulse
from .pulse import Lesson, Packed, Shape

AMPLITUDE = 0.7
TESTS = ("single", "multi", "change")


def _totals(predicted, actual):
    """Pool scalar observations, preserving the lesson and history-control axes."""
    p = predicted.flatten(2).double()
    y = actual.flatten().double().expand_as(p)
    weight = y.abs()
    credit = 0.5 * (weight + p.sign() * y)
    return torch.stack(
        (
            p.new_full(p.shape[:2], p.shape[-1]),
            (y != 0).sum(-1),
            weight.sum(-1),
            credit.sum(-1),
            y.square().sum(-1),
            p.square().sum(-1),
            (p - y).square().sum(-1),
        ),
        -1,
    )


def _scores(row):
    n, nonzero, weight, correct, actual, predicted, error = row
    if not n:
        return None  # No simultaneous interventions on one-motor bodies.
    finite = all(map(math.isfinite, row))
    skill = gain = None
    if finite and actual:
        skill = 1 - error / actual
        gain = math.sqrt(predicted) / math.sqrt(actual)
        # A finite but diverging model can overflow the ratio for a tiny target.
        finite = math.isfinite(skill) and math.isfinite(gain)
    return {
        "count": int(n),
        "nonzero": int(nonzero),
        "finite": finite,
        "actual_rms": math.sqrt(actual / n) if math.isfinite(actual) else None,
        "predicted_rms": math.sqrt(predicted / n) if math.isfinite(predicted) else None,
        "direction": correct / weight if finite and weight else None,
        "skill": skill if finite else None,
        "gain": gain if finite else None,
    }


def _input(net, value):
    """Keep the simulator at its native precision, casting only the model's packet."""
    return pulse.copies(value.to(net.mix_weight), net.groups)


def _history(net, env, actions, history):
    """Replay the pretraining packets through the observation at time history."""
    world = env.start()
    x, reward, u = env.observe(world), torch.zeros_like(env.elapsed), env.u
    last_x, last_r = x, reward
    h = net.start(_input(net, x), _input(net, u))
    half, price = torch.full_like(reward, 0.5), torch.full_like(reward, 0.25)
    for t in range(history + 1):
        noise = env.noise[t - t % 2]
        packet = x, x - last_x, reward, reward - last_r, u, noise, half if t else env.elapsed, price
        h, _ = net(h, *(_input(net, v) for v in packet))
        if t == history:
            break
        last_x, last_r, u = x, reward, actions[t]
        world, result = env.step(world, u, t)
        x, reward = env.observe(world, t + 1), env.feedback(result, t + 1)
    return world, h, x, reward, noise, price


def _measure(net, env, history, horizon, pattern, joint, query_ticks=1):
    actions = pulse.signals(env.commands, pattern)
    world, h, x, reward, noise, price = _history(net, env, actions, history)
    g, (batch, motors) = net.groups, env.u.shape
    inputs = tuple(_input(net, v) for v in (x, reward, noise, price))
    axes = AMPLITUDE * torch.eye(motors, device=x.device, dtype=x.dtype)
    commands = [axis.expand_as(env.u) for axis in axes.unbind()] + [actions[history]]

    def forecast(memory):
        # Bound peak memory independently of the number of intervention pairs.
        effects = []
        for command in commands:
            a = _input(net, command)
            high, low = pulse.shared_queries(net, memory, *inputs, a, -a, joint, held_ticks=query_ticks)
            effects.append(high[0] - low[0])
        # The last positive branch is the actual action. Training targets 5 * dx.
        return torch.stack([*effects, high[0]], 1).unflatten(0, (g, batch)) / 5

    forecasts = [forecast(h)]
    if batch > 1:
        permuted = h.unflatten(0, (g, batch)).roll(1, 1).flatten(0, 1)
        forecasts.append(forecast(permuted))
    predicted = torch.stack(forecasts, 1)

    # Commit every forecast before looking at any label. All forks inherit the
    # same physical state, queue and future events. Only the held command varies.
    effects = []
    for command in commands:
        high, _ = pulse.consequence(env, world, command, history, horizon)
        low, _ = pulse.consequence(env, world, -command, history, horizon)
        effects.append(high - low)
    actual = torch.stack([*effects, high - x], 1)
    single = _totals(predicted[..., :motors, :], actual[:, :motors])
    multi = _totals(predicted[..., motors, :], actual[:, motors]) if motors > 1 else torch.zeros_like(single)
    change = _totals(predicted[..., -1, :], actual[:, -1])
    return torch.stack((single, multi, change), 2)


def _summarize(totals, lessons):
    def scores(row):
        return {key: _scores(values) for key, values in zip(TESTS, row, strict=True)}

    result = {}
    for lesson, rows in zip(lessons, totals.tolist(), strict=True):
        result[lesson.name] = scores(rows[0]) | {"permuted": scores(rows[1]) if len(rows) > 1 else None}
    return result


@torch.no_grad()
def evaluate(
    net: Packed,
    lessons: tuple[Lesson, ...],
    *,
    shapes: tuple[Shape, ...],
    batch=64,
    history=16,
    seed=2230000,
    horizon=1,
    pattern="white",
    tape_steps=None,
    query_ticks=1,
) -> dict:
    """Score one final decision per fresh life, pooling raw totals before taking ratios.

    Set tape_steps to a common length across comparisons to keep world draws and
    command prefixes fixed. The next stream command is still indexed by history.
    """
    batch, history, seed, horizon = map(index, (batch, history, seed, horizon))
    if not shapes or batch < 1 or history < 0 or horizon < 1:
        raise ValueError("Expected shapes, positive batch and horizon, and nonnegative history")
    tape_steps = history + horizon if tape_steps is None else index(tape_steps)
    if tape_steps < history + horizon:
        raise ValueError("tape_steps must cover history + horizon")
    if len(lessons) != net.groups or len({lesson.name for lesson in lessons}) != net.groups:
        raise ValueError("Each packed network needs a uniquely named lesson")
    device = net.mix_weight.device
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        joint = None
        if any(lesson.couple for lesson in lessons):
            joint = torch.tensor([lesson.couple for lesson in lessons], dtype=torch.bool, device=device)
            joint = joint.repeat_interleave(2 * batch)
        # Draw every world before a randomized history pattern can consume RNG.
        worlds = [pulse.generate(shape, batch, tape_steps, device) for shape in shapes]
        rows = torch.stack([_measure(net, env, history, horizon, pattern, joint, query_ticks) for env in worlds]).cpu()

    families = defaultdict(list)
    for shape, row in zip(shapes, rows, strict=True):
        families[shape.family].append(row)
    return {
        "protocol": {
            "seed": seed,
            "device": str(device),
            "dtype": str(net.mix_weight.dtype),
            "batch": batch,
            "history": history,
            "horizon": horizon,
            **({"query_ticks": query_ticks} if query_ticks != 1 else {}),
            "tape_steps": tape_steps,
            "pattern": pattern,
            "shapes": [{"family": s.family, "sensors": int(s.sensors), "motors": int(s.motors)} for s in shapes],
            "readout": {lesson.name: "joint" if lesson.couple else "single" for lesson in lessons},
            "single": f"+/-{AMPLITUDE} on each motor separately, others zero",
            "multi": "next stream command versus its negative, bodies with at least two motors",
            "change": "sensor change under the next stream command relative to the current reading",
            "timing": "after history transitions, hold each branch for horizon 40 ms steps",
            "permuted": "roll whole final hidden states by one life within each lesson" if batch > 1 else None,
            "pooling": "pool scalar readings, weight direction by absolute effect, give ties half credit",
            "skill": "1 - squared error / squared target, null for zero target energy",
            "gain": "predicted RMS / actual RMS",
        },
        "by_family": {name: _summarize(sum(parts), lessons) for name, parts in families.items()},
        "by_lesson": _summarize(rows.sum(0), lessons),
    }
