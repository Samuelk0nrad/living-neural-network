"""Change generative physics while keeping the observed wires and two-step learner fixed."""

from functools import partial

import numpy as np

from ...worlds.base import DT
from .. import latency_training
from ..data import LENGTH
from ..worlds import FAMILIES, Batch
from . import scale_data, streams, tick_feedback

# Directional coupling, faster response, tick-averaged reward.
CASES = {
    "unchanged": (False, False, False),
    "direction": (True, False, False),
    "response": (False, True, False),
    "combined": (True, True, False),
    "feedback": (False, False, True),
    "all": (True, True, True),
}


def selected(init, layout, family, delays):
    rng = np.random.default_rng([init, 7317, layout, FAMILIES.index(family)])
    active = np.zeros(len(delays), dtype=bool)
    for lag in (0, 2):
        ids = np.flatnonzero(delays == lag)
        if not len(ids) or len(ids) % 2:
            raise ValueError("Need an even number of worlds for each delay")
        active[rng.permutation(ids)[: len(ids) // 2]] = True
    if 2 * active.sum() != len(delays):
        raise ValueError("Expected balanced immediate and delayed visits")
    return active


def mask(init, layout, n):
    delays = latency_training.delays(init, layout, n, "ends")
    return np.concatenate(
        [selected(init, layout, f, d) for f, d in zip(FAMILIES, np.split(delays, len(FAMILIES)), strict=True)]
    )


class HiddenDrive(Batch):
    """Let the original command queue feed the same hidden dynamics on every fork."""

    def __init__(self, rng, count, *, init, layout, case, **kwargs):
        super().__init__(rng, count, **kwargs)
        self.direction, response, average = CASES[case]
        self.active = selected(init, layout, self.family, self._delay[:, 0])[:, None]
        params = np.random.default_rng([init, 7318, layout, FAMILIES.index(self.family)])
        # Use fixed, independent draws even when only one factor changes.
        angle = params.uniform(-np.pi, np.pi, (count, 1))
        self.axis = np.column_stack((np.cos(angle), np.sin(angle)))
        self.squeeze = params.uniform(0, 1, (count, 1))
        phi = params.uniform(-np.pi, np.pi, (count, 1))
        self.rate = np.column_stack((np.cos(phi), np.sin(phi))) * params.uniform(1, 6, (count, 1))
        self.turn_response = -np.expm1(-DT / params.uniform(0.03, 0.2, (count, 1)))
        self.phase = np.zeros((count, 1))
        self.omega = np.zeros_like(self.phase)
        self.step_index = 0
        self.frames = np.zeros((count, self.ticks, self.sensors)) if average else None
        if response:
            # Pair effective drag with a per-episode target speed. The intended
            # speed is exact in an isolated unit-gain axis without external forces.
            drag = params.uniform(8, 24, (count, 1))
            speed = params.uniform(0.6, 2.4, (count, 1))
            self._gain = np.where(self.active, self._gain / 17 * drag * speed, self._gain)
            self._drag = np.where(self.active, drag, self._drag)
        self.nominal = np.sqrt(np.mean(self._gain**2, axis=1, keepdims=True))

    def _tick(self, requested):
        # requested is the vector actually applied *after* motor delay. Using
        # the queued request here prevents the future command leaking into yaw.
        if self.direction:
            turn = (requested * self.rate).sum(1, keepdims=True) / self.nominal
            self.omega += self.turn_response * (np.where(self.active, turn, 0.0) - self.omega)
            self.phase += DT * self.omega
            projected = requested - self.squeeze * (requested * self.axis).sum(axis=1, keepdims=True) * self.axis
            x, y = projected[:, :1], projected[:, 1:]
            c, s = np.cos(self.phase), np.sin(self.phase)
            rotated = np.column_stack((c * x - s * y, s * x + c * y))
            requested = np.where(self.active, rotated, requested)
        super()._tick(requested)
        if self.frames is not None:
            self.frames[:, self.step_index] = self._read()
            self.step_index = (self.step_index + 1) % self.ticks


def labelled(init, layout, case, n=scale_data.EPISODES):
    factory = partial(HiddenDrive, init=init, layout=layout, case=case)
    average = CASES[case][2]
    raw, actions, ticks = streams.trajectories(init, layout, n, LENGTH, factory=factory, log_ticks=average)
    # Share the exact reached targets and endpoint scores in the original code.
    reference = streams.goals(init, raw, actions, independent=False)
    if not average:
        return reference
    relabeled, score = tick_feedback.score(init, layout, raw, actions, ticks, average=True)
    mask_rows = mask(init, layout, n)
    path, _, branches, rewards = reference
    if not np.array_equal(path, relabeled[:, : LENGTH + 1]) or not np.array_equal(
        branches, relabeled[:, LENGTH + 1 :].reshape(branches.shape)
    ):
        raise ValueError("Reward timing changed the observations")
    rewards[mask_rows] = score[mask_rows]
    return reference


def dataset(init, layout, case, blocks=8):
    result = None
    for b in range(blocks):
        seed = scale_data.block_seed(init, b)
        batch = streams.pack(labelled(seed, layout, case), 8)
        if result is None:
            result = tuple(np.empty((blocks * len(a), *a.shape[1:]), dtype=a.dtype) for a in batch)
        for out, a in zip(result, batch, strict=True):
            out[b * len(a) : (b + 1) * len(a)] = a
    return result
