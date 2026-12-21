"""Evaluation-only differential drive with hidden heading and two anonymous commands."""

from math import cos, expm1, pi, remainder, sin, tau

import numpy as np

from ..transfer import TICKS
from ..worlds.base import DT, closeness

TRACK = 0.4  # metres between the two wheel contact points


class Rover:
    """The observer sees only the fixed goal minus axle midpoint, in world axes."""

    motors = 2
    crashes = 0

    def __init__(self, seed: int, delayed: bool = False):
        rng = np.random.default_rng([seed, 753])
        self._position = np.zeros(2)
        self._heading = rng.uniform(-pi, pi)
        bearing = rng.uniform(-pi, pi)
        self._target = rng.uniform(0.45, 1.15) * np.array([cos(bearing), sin(bearing)])
        self._order = rng.permutation(2)
        self._polarity = rng.choice((-1.0, 1.0), 2)
        self._gain = rng.uniform(0.8, 1.4, 2)  # m/s at full command, left and right
        self._lag = rng.uniform(0.05, 0.12)
        self._response = -expm1(-DT / self._lag)
        self._speed = np.zeros(2)
        self._pending = np.zeros(2) if delayed else None

    @property
    def observation(self) -> np.ndarray:
        offset = self._target - self._position
        offset.setflags(write=False)
        return offset

    def _tick(self, requested):
        # Exact wheel distances for a first-order speed response held for DT.
        change = self._response * (requested - self._speed)
        left, right = requested * DT - self._lag * change
        self._speed += change

        # Integrate the mean twist along its arc. The chord expression remains
        # well conditioned through straight motion and rotation in place.
        turn = (right - left) / TRACK
        half = turn / 2
        chord = (left + right) / 2 * (sin(half) / half if half else 1.0)
        self._position[0] += chord * cos(self._heading + half)
        self._position[1] += chord * sin(self._heading + half)
        self._heading = remainder(self._heading + turn, tau)
        return closeness(np.linalg.norm(self._target - self._position), 0.4)

    def view(self):
        """Physical pose for observers. The learner still gets only two offsets."""
        return {
            "pos": self._position.tolist(),
            "heading": float(self._heading),
            "target": self._target.tolist(),
            "track": TRACK,
        }

    def step(self, action: np.ndarray, *, on_tick=None, ticks=TICKS) -> float:
        """Average the distance reward over a command, normally 100 ms."""
        if type(ticks) is not int or ticks < 1:
            raise ValueError("A command must last a positive whole number of ticks")
        command = np.asarray(action, dtype=float)
        if command.shape != (self.motors,) or not np.isfinite(command).all():
            raise ValueError("Expected two finite motor commands")
        command = np.clip(command, -1, 1)
        if self._pending is not None:
            command, self._pending = self._pending, command
        requested = self._gain * self._polarity * command[self._order]
        if on_tick is None:
            return sum(self._tick(requested) for _ in range(ticks)) / ticks
        rewards = []
        for _ in range(ticks):
            rewards.append(self._tick(requested))
            on_tick()
        return sum(rewards) / ticks
