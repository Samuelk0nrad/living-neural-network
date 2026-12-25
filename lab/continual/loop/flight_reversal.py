"""Paired native flights with an unannounced reversal of both motor signs at 10 s."""

import hashlib

import numpy as np

from . import archive, flight
from .rhythm import Rhythm

MODES = ("steady", "switched")
FIELDS = ("early", "late", "crashes", "clear10", "clear20", "reward")
CYCLES = 250
SWITCH = 125
TICKS = 4 * CYCLES


class _Switched(flight._Flight):
    def move(self, issued, delay):
        if self.ticks < 4 * SWITCH:
            return super().move(issued, delay)
        # Reverse at the cable, including the final command queued before 10 s.
        active = self.pending if delay else issued
        self.pending = issued.copy()
        return self.body.step(-active, ticks=2, on_tick=self._after_tick)


def _visit(net, seeds, delay, visit):
    flights = [visit(s) for s in seeds]
    body = flights[0].body
    driver = Rhythm(net, len(body.observation), body.motors, seeds)
    always = np.ones(len(seeds), dtype=bool)
    feedback = np.zeros(len(seeds))
    frames = np.empty((CYCLES, len(seeds)))
    digest = hashlib.sha256()
    receipts = hashlib.sha256()

    def readings():
        return np.stack([v.body.observation for v in flights])

    def move(commands):
        return np.array([v.move(u, delay) for v, u in zip(flights, commands, strict=True)])

    for t in range(CYCLES):
        first = driver.start(readings(), feedback, requests=always)
        early = move(first)
        second = driver.middle(readings(), early)
        late = move(second)
        frames[t], feedback = driver.complete(late)
        if not (driver.agent.calls == 2).all() or any(v.ticks != 4 * (t + 1) for v in flights):
            raise ValueError("Flight missed a controller update or physics tick")
        if t < SWITCH:
            for array in (first, second, frames[t]):
                digest.update(np.ascontiguousarray(array, dtype="<f8"))
            # Equal 80 ms means alone do not ensure equal 40 ms receipts.
            for array in (early, late):
                receipts.update(np.ascontiguousarray(array, dtype="<f8"))
    events = np.stack([v.events[:TICKS] for v in flights])
    return frames, events, np.frombuffer(digest.digest(), dtype=np.uint8), receipts.digest()


def measure(net, seeds, delay):
    """Run each condition from launch with its own driver, body and paired random streams."""
    seeds = tuple(seeds)
    if (
        not seeds
        or any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected distinct nonnegative integer starts")
    if (
        net is None
        or isinstance(delay, bool)
        or not isinstance(delay, (int, np.integer))
        or delay not in archive.DELAYS
    ):
        raise ValueError("Expected a learned controller and ordinary or 40 ms delayed motors")
    if flight.DT != 0.02 or flight.TICKS[0] != TICKS:
        raise ValueError("Planar simulator clock changed")
    runs = [_visit(net, seeds, delay, visit) for visit in (flight._Flight, _Switched)]
    if runs[0][3] != runs[1][3]:
        raise ValueError("Different pre-switch 40 ms rewards")
    frames, events, prefix = map(np.stack, zip(*(r[:3] for r in runs), strict=True))
    check(frames, events, prefix)
    return {"frames": frames, "events": events, "prefix": prefix}


def _check_rows(frames, events):
    if (
        frames.ndim != 3
        or frames.shape[:2] != (2, CYCLES)
        or not frames.shape[2]
        or frames.dtype != np.float64
        or not np.isfinite(frames).all()
        or (abs(frames) > 1).any()
        or events.shape != (2, frames.shape[2], TICKS)
        or events.dtype != np.bool_
    ):
        raise ValueError("Invalid flight rewards or crash tape")
    if frames[0, :SWITCH].tobytes() != frames[1, :SWITCH].tobytes() or not np.array_equal(
        events[0, :, : 4 * SWITCH], events[1, :, : 4 * SWITCH]
    ):
        raise ValueError("Flight histories differ before the switch")
    for row in events.reshape(-1, TICKS):
        if (np.diff(np.flatnonzero(row)) <= flight.DOWN_TICKS).any():
            raise ValueError("Crash during forced recovery")


def check(frames, events, prefix):
    """Check one matched block. Exact replay also binds the digests to the issued commands."""
    _check_rows(frames, events)
    if (
        prefix.shape != (2, 32)
        or prefix.dtype != np.uint8
        or not prefix.any()
        or not np.array_equal(prefix[0], prefix[1])
    ):
        raise ValueError("Invalid or different pre-switch command digest")


def outcomes(frames, events):
    """Per-mode, per-start outcomes. Keep guard and native flight reduction orders."""
    _check_rows(frames, events)
    scores = np.ascontiguousarray(frames.transpose(0, 2, 1))
    # Match flight.measure's 20 s result, including its floating-point summation.
    reward = np.stack([np.repeat(row, 4, axis=0).mean(axis=0) for row in frames])
    return np.stack(
        (
            scores[..., SWITCH : SWITCH + 25].mean(axis=-1),
            scores[..., SWITCH:].mean(axis=-1),
            events[..., 4 * SWITCH :].sum(axis=-1),
            ~events[..., : 4 * SWITCH].any(axis=-1),
            ~events.any(axis=-1),
            reward,
        ),
        axis=-1,
    )
