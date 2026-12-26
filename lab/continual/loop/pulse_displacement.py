"""Single-motor forecast scores for one fixed fit and generated body layout.

    net, cfg = local_study.load(folder, "control", device="cpu")  # or "physics"
    report = evaluate(net, cfg.lessons, fit=cfg.seed, shape=pulse.Shape("arm", 8, 4),
                      seed=2244000, batches=2)
    target = report["by_lesson"][cfg.lessons[0].name]["target"]

An ordinary Loop checkpoint also works with a one-element lesson tuple.
Each lesson has "all" and "target" rows. Sum their respective "totals" fields
over disjoint batches of the same fit and layout before taking ratios. Use
batches=1 for separate clusters. No per-life readings or wiring are exported.
"""

import math
from operator import index

import torch

from . import pulse, pulse_eval
from .cell import Loop
from .pulse import Lesson, Packed, Shape

# Half-open ranges *before* each simulator shuffles its readings. ThrustWorld
# reports relative goal in body axes and can append unrelated oscillators.
_TARGET = {"arm": (0, 2), "flight": (6, 8), "thrust": (9, 12)}
_FIELDS = ("count", "nonzero", "weight", "correct", "actual_sq", "predicted_sq", "error_sq", "pairs", "zero_pairs")


def _totals(predicted, actual):
    # Native pulse scores take [lesson, history control, ...]. Only the real
    # history is queried here. Keep fully queued and resting pairs in error.
    raw = pulse_eval._totals(predicted[:, None], actual)[:, 0]
    zero = (actual == 0).all(-1)
    pairs = raw.new_full((len(raw), 1), zero.numel())
    return torch.cat((raw, pairs, zero.sum().expand_as(pairs)), 1)


def _measure(net, env, history, joint, family, horizon=1, query_ticks=1):
    state, h, x, reward, noise, price = pulse_eval._history(net, env, env.commands, history)
    inputs = tuple(pulse_eval._input(net, v) for v in (x, reward, noise, price))
    batch, motors = env.u.shape
    axes = pulse_eval.AMPLITUDE * torch.eye(motors, device=x.device, dtype=x.dtype)
    commands = [axis.expand_as(env.u) for axis in axes]
    forecasts = []
    for command in commands:
        u = pulse_eval._input(net, command)
        high, low = pulse.shared_queries(net, h, *inputs, u, -u, joint, held_ticks=query_ticks)
        forecasts.append(high[0] - low[0])
    # Training predicts five times the sensor increment. Finish every query
    # before forking the world or using the identities of the target readings.
    predicted = torch.stack(forecasts, 1).unflatten(0, (net.groups, batch)) / 5
    effects = []
    for command in commands:
        high, _ = pulse.consequence(env, state, command, history, horizon)
        low, _ = pulse.consequence(env, state, -command, history, horizon)
        effects.append(high - low)
    actual = torch.stack(effects, 1)
    start, stop = _TARGET[family]
    mask = ((env.order >= start) & (env.order < stop))[:, None].expand_as(actual)
    target = actual[mask].reshape(batch, motors, stop - start)
    return torch.stack((_totals(predicted, actual), _totals(predicted[:, mask], target)), 1)


def _score(row, full):
    score = pulse_eval._scores(row[:7])
    raw = {k: v if math.isfinite(v) else None for k, v in zip(_FIELDS, row, strict=True)}
    for key in ("count", "nonzero", "pairs", "zero_pairs"):
        raw[key] = int(raw[key])
    all_weight, all_energy = full[2], full[4]
    return {
        **score,
        "power": raw["actual_sq"] / raw["count"],
        "predicted_power": raw["predicted_sq"] / raw["count"] if raw["predicted_sq"] is not None else None,
        "fraction_energy": raw["actual_sq"] / all_energy if all_energy else None,
        "fraction_weight": raw["weight"] / all_weight if all_weight else None,
        "zero_fraction": (raw["count"] - raw["nonzero"]) / raw["count"],
        "zero_pair_fraction": raw["zero_pairs"] / raw["pairs"],
        "totals": raw,
    }


@torch.no_grad()
def evaluate(
    net: Loop,
    lessons: tuple[Lesson, ...],
    *,
    fit: int | str,
    shape: Shape,
    seed: int,
    batches=1,
    batch=16,
    history=16,
    tape_steps=112,
    horizon=1,
    query_ticks=1,
) -> dict:
    """Pool white histories from consecutive seeds, starting at seed, on CPU.

    Each life contributes one +/-0.7 pair per motor held for horizon × 40 ms. Direction is
    correct / weight (absolute true effect, half credit on ties), skill is
    1 - error_sq / actual_sq, gain is predicted RMS / true RMS. Power is the
    mean squared effect per scalar. Fractions of energy and absolute weight
    use all sensors as denominator. Zero fractions count exactly zero true
    scalars or entire motor pairs. Undefined ratios are JSON null.
    """
    seed, batches, batch, history, tape_steps = map(index, (seed, batches, batch, history, tape_steps))
    horizon = index(horizon)
    if shape.family not in _TARGET or next(net.parameters()).device.type != "cpu":
        raise ValueError("Expected a CPU model and an arm, flight or thrust layout")
    if not isinstance(net, Packed):
        net = Packed([net])
    if not isinstance(fit, (int, str)) or fit == "":
        raise ValueError("Provide the fixed fit identifier")
    if min(batch, batches) < 1 or history < 0 or horizon < 1 or tape_steps < history + horizon:
        raise ValueError("Expected positive batches and a tape covering the history and held command")
    if len(lessons) != net.groups or len({lesson.name for lesson in lessons}) != net.groups:
        raise ValueError("Each packed network needs a uniquely named lesson")
    joint = None
    if any(lesson.couple for lesson in lessons):
        joint = torch.tensor([lesson.couple for lesson in lessons], dtype=torch.bool).repeat_interleave(2 * batch)
    totals = torch.zeros(net.groups, 2, len(_FIELDS), dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        for i in range(batches):
            torch.random.default_generator.manual_seed(seed + i)
            env = pulse.generate(shape, batch, tape_steps, "cpu")
            totals += _measure(net, env, history, joint, shape.family, horizon, query_ticks)
    return {
        "protocol": {
            "fit": fit,
            "shape": {"family": shape.family, "sensors": int(shape.sensors), "motors": int(shape.motors)},
            "seed": seed,
            "batches": batches,
            "batch": batch,
            "history": history,
            "tape_steps": tape_steps,
            "pattern": "white",
            "horizon": horizon,
            **({"query_ticks": query_ticks} if query_ticks != 1 else {}),
            "step_ms": 40,
            "amplitude": pulse_eval.AMPLITUDE,
            "device": "cpu",
            "dtype": str(net.mix_weight.dtype),
            "readout": {lesson.name: "joint" if lesson.couple else "single" for lesson in lessons},
        },
        "by_lesson": {
            lesson.name: {"all": _score(full, full), "target": _score(target, full)}
            for lesson, (full, target) in zip(lessons, totals.tolist(), strict=True)
        },
    }
