"""Seeded, batched mechanics for learning action effects and reward."""

from copy import copy

import numpy as np

from ..worlds.base import DT

FAMILIES = ("slide", "lattice", "rotors", "contact")
HOLDOUT = "cable"  # Reserved for confirmation, never include in a training mixture.
TICKS = 5


def _permutations(rng, count, width):
    return rng.random((count, width)).argsort(axis=1)


class Batch:
    """Independent episodes of one family. Only observation and reward go to the learner."""

    def __init__(
        self,
        rng: np.random.Generator,
        count: int,
        *,
        family: str,
        sensors: int = 2,
        motors: int = 2,
        randomized: bool = True,
        ticks: int = TICKS,
        delay_ticks: np.ndarray | None = None,
    ):
        if family not in (*FAMILIES, HOLDOUT):
            raise ValueError(f"Unknown physical family {family!r}")
        if min(count, sensors, motors) < 1:
            raise ValueError("count, sensors and motors must be positive")
        if type(ticks) is not int or ticks < 1:
            raise ValueError("A command must last a positive whole number of ticks")
        self.ticks = ticks
        self._delay = None
        if delay_ticks is not None:
            delay = np.asarray(delay_ticks)
            if delay.shape != (count,) or delay.dtype.kind not in "iu" or np.any((delay < 0) | (delay >= ticks)):
                raise ValueError("Expected one integer delay per episode, shorter than the command interval")
            self._delay = delay[:, None].copy()
            # The motor map is constant through a life. Queue its requested
            # vector before the usual actuator dynamics, including on forks.
            self._pending = np.zeros((count, 2))
        self.family, self.count = family, count
        self.sensors, self.motors = sensors, motors
        # A change in wiring size or body topology must not shift the exploration
        # stream. A fixed-physics run draws the same values and uses midpoints.
        pose, senses, drives, physics = (np.random.default_rng(seed) for seed in rng.integers(2**63, size=4))

        def coefficient(low, high, shape=(count, 1)):
            values = physics.uniform(low, high, shape)
            if not randomized:
                values.fill((low + high) / 2)
            return values

        nodes = {"lattice": 3, "contact": 2, HOLDOUT: 2}.get(family, 1)
        self._x = np.zeros((nodes, count, 2))
        self._v = np.zeros_like(self._x)
        self._x[0] = pose.uniform(-0.35, 0.35, (count, 2))
        self._goal = pose.uniform(-1, 1, (count, 2))
        if nodes > 1:
            angle = pose.uniform(-np.pi, np.pi, count)
            offset = 0.36 * np.column_stack((np.cos(angle), np.sin(angle)))
            self._x[1] = self._x[0] + offset
            if nodes > 2:
                self._x[2] = self._x[0] + offset[:, ::-1] * [-1, 1]

        self._gain = coefficient(12, 22, (count, motors))
        self._response = -np.expm1(-DT / coefficient(0.01, 0.12))
        self._drag = coefficient(2, 5)
        self._bounce = coefficient(0.1, 0.9)
        self._gravity = coefficient(-1.5, 1.5, (count, 2))
        self._inverse_mass = 1 / coefficient(0.7, 1.5, (nodes, count, 1))
        if family == "lattice":
            # Chain, fork or triangle. Planar springs restore the initial vector
            # between two nodes. All start with zero extension.
            graph = pose.integers(3, size=(count, 1))
            self._edges = []
            for i, j, connected in ((0, 1, True), (1, 2, graph != 1), (0, 2, graph != 0)):
                rest = self._x[j] - self._x[i]
                self._edges.append((i, j, rest, connected * coefficient(12, 48)))
        elif family == "rotors":
            self._gravity_rate = coefficient(4, 14)
            self._gear = coefficient(2, 8)
        elif family == HOLDOUT:
            self._length = coefficient(0.4, 0.65)
            self._stiffness = coefficient(25, 80)

        # Randomly rotate an evenly spaced fan of motor axes and scramble its cables.
        angles = drives.uniform(-np.pi, np.pi, (count, 1))
        angles = angles + _permutations(drives, count, motors) * np.pi / motors
        signs = drives.choice([-1.0, 1.0], (count, 1, motors))
        self._axes = np.stack((np.cos(angles), np.sin(angles)), axis=1) * signs
        self._axes /= np.sqrt(max(1, motors / 2))
        self._drive = np.zeros((count, 2))
        self._channels = _permutations(senses, count, 2)[:, :sensors]
        self._sign = senses.choice([-1.0, 1.0], (count, sensors))
        if sensors > 2:
            self._extras = _permutations(senses, count, sensors - 2)
        if sensors > 8:
            projection = senses.normal(size=(count, sensors - 8, 6))
            self._projection = projection / np.linalg.norm(projection, axis=2, keepdims=True)
        self._observation = self._read()

    def _read(self):
        readings = np.take_along_axis(self._goal - self._x[0], self._channels, axis=1)
        if self.sensors > 2:
            extra = np.column_stack((self._v[0] / 4, self._x[0], self._drive / 40))
            if self.sensors > 8:
                extra = np.column_stack((extra, np.matvec(self._projection, extra)))
            readings = np.column_stack((readings, np.take_along_axis(extra, self._extras, axis=1)))
        readings *= self._sign
        readings.setflags(write=False)
        return readings

    @property
    def observation(self) -> np.ndarray:
        return self._observation

    def fork(self, rows):
        """Copy the selected worlds. Repeated indices give independent alternative futures."""
        rows = np.asarray(rows)
        if rows.ndim != 1 or not len(rows) or rows.dtype.kind not in "iu" or np.any((rows < 0) | (rows >= self.count)):
            raise ValueError("Expected one or more valid episode indices")
        child = copy(self)
        child.count = len(rows)
        rows = rows.astype(np.intp, copy=False)
        # Node arrays are node × episode × coordinate. All other arrays,
        # including the previous drive still in flight, start with episode.
        for key, value in vars(self).items():
            if isinstance(value, np.ndarray):
                axis = 1 if key in ("_x", "_v", "_inverse_mass") else 0
                setattr(child, key, value.take(rows, axis=axis))
        if self.family == "lattice":
            child._edges = [(i, j, rest[rows], k[rows]) for i, j, rest, k in self._edges]
        child._observation.setflags(write=False)
        return child

    def _collide(self):
        # Two smooth disks with radius 0.15. Correct penetration and reflect
        # closing normal speed, weighting both corrections by inverse mass.
        delta = self._x[1] - self._x[0]
        distance = np.linalg.norm(delta, axis=1, keepdims=True)
        normal = delta / np.maximum(distance, 1e-12)
        normal[distance[:, 0] < 1e-12] = [1, 0]
        speed = ((self._v[1] - self._v[0]) * normal).sum(axis=1, keepdims=True)
        impulse = np.where(distance < 0.3, -(1 + self._bounce) * np.minimum(0, speed), 0)
        depth = np.maximum(0, 0.3 - distance)
        share = normal / (self._inverse_mass[0] + self._inverse_mass[1])
        for i, direction in enumerate((-1, 1)):
            correction = direction * self._inverse_mass[i] * share
            self._x[i] += depth * correction
            self._v[i] += impulse * correction

    def _tick(self, requested):
        self._drive += self._response * (requested - self._drive)
        forces = -self._drag * self._v
        forces[0] += self._drive
        if self.family == "lattice":
            for i, j, rest, k in self._edges:
                spring = k * (self._x[j] - self._x[i] - rest)
                forces[i] += spring
                forces[j] -= spring
        elif self.family == HOLDOUT:
            delta = self._x[1] - self._x[0]
            distance = np.linalg.norm(delta, axis=1, keepdims=True)
            pull = self._stiffness * (1 - self._length / np.maximum(distance, self._length))
            forces[0] += pull * delta
            forces[1] -= pull * delta

        if self.family == "rotors":
            # Two side-by-side angles. The elastic gear prefers opposite rotations.
            forces[0] -= self._gear * self._x[0].sum(axis=1, keepdims=True)
            gravity = -self._gravity_rate * np.sin(self._x)
        else:
            gravity = self._gravity
        self._v += DT * (forces * self._inverse_mass + gravity)
        self._x += DT * self._v
        if self.family == "contact":
            self._collide()
        outward = (np.abs(self._x) > 1.5) & (self._v * self._x > 0)
        np.multiply(self._v, -self._bounce, out=self._v, where=outward)
        np.clip(self._x, -1.5, 1.5, out=self._x)

    def step(self, commands: np.ndarray) -> np.ndarray:
        """Hold for the requested interval (default 100 ms) and return each reward."""
        commands = np.asarray(commands, dtype=float)
        if commands.shape != (self.count, self.motors) or not np.isfinite(commands).all():
            raise ValueError("Expected one finite command per episode and motor")
        requested = np.matvec(self._axes, self._gain * np.clip(commands, -1, 1))
        if self._delay is None:
            for _ in range(self.ticks):
                self._tick(requested)
        else:
            for tick in range(self.ticks):
                self._tick(np.where(tick < self._delay, self._pending, requested))
            self._pending = requested
        self._observation = self._read()
        distance2 = np.sum(self._observation[:, :2] ** 2, axis=1)
        return 2 / (1 + distance2 / 0.6**2) - 1


def generate(
    rng: np.random.Generator,
    count: int,
    steps: int,
    *,
    family: str,
    sensors: int = 2,
    motors: int = 2,
    randomized: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return observation, bounded command and resulting reward sequences per body."""
    if steps < 1:
        raise ValueError("steps must be positive")
    batch = Batch(rng, count, family=family, sensors=sensors, motors=motors, randomized=randomized)
    commands = rng.uniform(-1, 1, (steps, count, motors))
    readings = np.empty((steps + 1, count, sensors))
    rewards = np.empty((steps, count))
    readings[0] = batch.observation
    for t, command in enumerate(commands):
        rewards[t] = batch.step(command)
        readings[t + 1] = batch.observation
    return readings.swapaxes(0, 1), commands.swapaxes(0, 1), rewards.T
