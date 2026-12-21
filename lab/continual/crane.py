"""Evaluation only. A trolley carries a freely swinging load on a rigid link."""

from math import cos, expm1, hypot, sin

import numpy as np

from ..transfer import TICKS
from ..worlds.base import DT, closeness

HEIGHT = 1.35
LIMIT = 1.05
GRAVITY = 9.81
SUBSTEPS = 4


class Crane:
    """Horizontal motor and passive pendulum. The scalar motor polarity is hidden.

    The speed-controlled trolley supplies the pivot acceleration. It stops
    inelastically at the rail ends. With zero motor command and a stationary
    pivot, the pendulum dissipates energy through joint damping alone.
    """

    motors = 1
    crashes = 0

    def __init__(self, seed):
        pose, wiring, physics = (np.random.default_rng([seed, 1670, k]) for k in range(3))
        self.x = self.speed = self.angle = self.spin = 0.0
        self.goal = float(pose.choice((-1, 1)) * pose.uniform(0.35, 0.9))
        self.length = float(physics.uniform(0.58, 1.02))
        self.lag = float(physics.uniform(0.06, 0.22))
        self.authority = float(physics.uniform(0.65, 1.3))
        self.damping = float(physics.uniform(0.12, 0.75))
        self._motor = int(wiring.choice((-1, 1)))
        self._order = wiring.permutation(5)
        self._sign = wiring.choice((-1, 1), 5)

    @property
    def load(self):
        return self.x + self.length * sin(self.angle), HEIGHT - self.length * cos(self.angle)

    @property
    def observation(self):
        x, _ = self.load
        vx = self.speed + self.length * cos(self.angle) * self.spin
        raw = np.array([self.goal - x, vx, self.speed, sin(self.angle), self.spin])
        values = raw[self._order] * self._sign
        values.setflags(write=False)
        return values

    def _advance(self, requested, h):
        # The speed servo follows its exact first-order response. Integrate the
        # passive joint at the midpoint, using the mean acceleration for h.
        if abs(self.x) >= LIMIT and requested * self.x >= 0 and not self.speed:
            requested = 0.0
        dv = (requested - self.speed) * -expm1(-h / self.lag)
        self.x += requested * h - self.lag * dv
        self.speed += dv
        acceleration = dv / h

        def angular(q, w):
            return -(GRAVITY * sin(q) + acceleration * cos(q)) / self.length - self.damping * w

        half = self.spin + 0.5 * h * angular(self.angle, self.spin)
        self.spin += h * angular(self.angle + 0.5 * h * self.spin, half)
        self.angle += h * half
        if abs(self.x) >= LIMIT and self.speed * self.x > 0:
            self.x = LIMIT if self.x > 0 else -LIMIT
            # At the stop the impulse on the load is along the rod. Preserve
            # its tangential speed as the pivot speed drops to zero.
            self.spin += self.speed * cos(self.angle) / self.length
            self.speed = 0.0

    def step(self, action, *, on_tick=None, ticks=TICKS):
        if type(ticks) is not int or ticks < 1:
            raise ValueError("A command must last a positive whole number of ticks")
        command = np.asarray(action, dtype=float)
        if command.shape != (1,) or not np.isfinite(command).all():
            raise ValueError("Expected one finite trolley command")
        requested = self._motor * self.authority * float(np.clip(command[0], -1, 1))
        total = 0.0
        for _ in range(ticks):
            for _ in range(SUBSTEPS):
                self._advance(requested, DT / SUBSTEPS)
            x, z = self.load
            total += closeness(hypot(x - self.goal, z - (HEIGHT - self.length)), 0.4)
            if on_tick is not None:
                on_tick()
        return total / ticks

    def view(self):
        x, z = self.load
        return {
            "pivot": [self.x, 0.0, HEIGHT],
            "load": [x, 0.0, z],
            "target": [self.goal, 0.0, HEIGHT - self.length],
            "angle": self.angle,
            "length": self.length,
            "limit": LIMIT,
        }
