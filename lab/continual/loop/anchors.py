"""Evaluation-only references on the same starts and cable as the streaming controller."""

import numpy as np

from ...worlds import DT
from .. import motion_check
from ..wired import PUBLIC
from . import archive, streaming

EXPERTS = tuple(name for name in streaming.MAIN if name in PUBLIC)
FIELDS = ("reward", "events", "seconds")
INTERVALS = 500
TICKS = 2


def _expert(body):
    """Encode privileged physical commands so they still travel through Wired.step."""
    outputs = body._world.expert()
    if set(outputs) != {port.name for port in body._actuators}:
        raise ValueError("Expert did not address every actuator")
    # The same signed permutation used to expose sensors inverts to_body on
    # actuator ports. Undo the additional flat permutation of the public cable.
    by_port = body._wiring.to_brain(outputs)
    command = np.empty(body.motors)
    for alias, indices in body._commands.items():
        command[indices] = by_port[alias]
    return command


def _run(name, seeds, delay, *, expert):
    rewards = np.empty((INTERVALS, len(seeds)))
    rows = np.empty((len(seeds), len(FIELDS)))
    for i, seed in enumerate(seeds):
        body = motion_check.body(name, seed)
        zero = pending = np.zeros(body.motors)
        first = INTERVALS
        for t in range(INTERVALS):
            issued = _expert(body) if expert else zero
            rewards[t, i] = body.step(pending if delay else issued, ticks=TICKS)
            pending = issued
            if body.crashes:
                first = min(first, t + 1)
        rows[i, 1:] = body.crashes, first * TICKS * DT
    # Use the same 80 ms grouping and summation order as streaming._scores.
    frames = 0.5 * (rewards[::2] + rewards[1::2])
    rows[:, 0] = np.repeat(frames, TICKS * 2, axis=0).mean(axis=0)
    return rows


def references(body, seeds, delay):
    """Return zero and, where available, expert rows in input seed order.

    Each float64 row holds mean 20 s reward, crash or fall count, and seconds
    through the first failing 40 ms interval, capped at 20. Use the count, not
    the capped time, to identify event-free visits on bodies that record them.
    """
    if not isinstance(body, str) or body not in archive.BODIES:
        raise ValueError("Expected a registered study body")
    if isinstance(delay, bool) or not isinstance(delay, (int, np.integer)) or delay not in archive.DELAYS:
        raise ValueError("Expected a motor delay of 0 or 40 ms")
    try:
        seeds = tuple(seeds)
    except TypeError as exc:
        raise ValueError("Expected a sequence of starts") from exc
    if (
        not seeds
        or any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected distinct nonnegative integer starts")
    seeds = tuple(map(int, seeds))
    result = {"zero": _run(body, seeds, delay, expert=False)}
    if body in EXPERTS:
        result["expert"] = _run(body, seeds, delay, expert=True)
    return result
