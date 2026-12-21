"""An evaluation-only rolling ball on a two-axis tilting tray."""

from math import cos, expm1, pi, sin

import numpy as np

from ..transfer import TICKS
from ..worlds.base import DT, closeness

RADIUS = 0.06
EDGE = 0.95
LIMIT = EDGE - RADIUS
GRAVITY = 9.81
SUBSTEPS = 4


class TiltTray:
    """A rolling sphere in plate coordinates under projected gravity and drag.

    The quasi-static model neglects inertial forces due to plate motion. Servo
    lag, authority, damping, bounce and cable assignments are hidden per trial.
    """

    motors = 2
    crashes = 0

    def __init__(self, seed):
        pose, wiring, physics = (np.random.default_rng([seed, 1601, k]) for k in range(3))
        self.position = pose.uniform(-0.15, 0.15, 2)
        bearing = pose.uniform(-pi, pi)
        self.target = pose.uniform(0.42, 0.76) * np.array([cos(bearing), sin(bearing)])
        self.velocity = np.zeros(2)
        self.angles = np.zeros(2)  # pitch about Y, roll about the local X
        self._motor_order = wiring.permutation(2)
        self._motor_sign = wiring.choice((-1, 1), 2)
        self._sensor_order = wiring.permutation(6)
        self._sensor_sign = wiring.choice((-1, 1), 6)
        self._tilt = physics.uniform(0.19, 0.36, 2)
        self._lag = physics.uniform(0.05, 0.13, 2)
        self._response = -np.expm1(-DT / SUBSTEPS / self._lag)
        self._drag = physics.uniform(0.3, 1.0)
        self._bounce = physics.uniform(0.28, 0.72)
        self._decay = -expm1(-DT / SUBSTEPS * self._drag)

    @property
    def observation(self):
        readings = np.concatenate((self.target - self.position, self.velocity, self.angles))
        cables = self._sensor_sign * readings[self._sensor_order]
        cables.setflags(write=False)
        return cables

    def _tick(self, request):
        h = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.angles += self._response * (request - self.angles)
            pitch, roll = self.angles
            acceleration = (5 * GRAVITY / 7) * np.array([sin(pitch), -cos(pitch) * sin(roll)])
            # Exact velocity and displacement for a constant slope during h.
            dv = (acceleration / self._drag - self.velocity) * self._decay
            self.position += (acceleration * h - dv) / self._drag
            self.velocity += dv
            for i in range(2):
                if abs(self.position[i]) > LIMIT:
                    edge = np.copysign(LIMIT, self.position[i])
                    self.position[i] = edge - self._bounce * (self.position[i] - edge)
                    self.velocity[i] *= -self._bounce
        return closeness(np.linalg.norm(self.target - self.position), 0.4)

    def view(self):
        return {
            "ball": self.position.tolist(),
            "angles": self.angles.tolist(),
            "target": self.target.tolist(),
            "radius": RADIUS,
            "edge": EDGE,
        }

    def step(self, action, *, on_tick=None, ticks=TICKS):
        if type(ticks) is not int or ticks < 1:
            raise ValueError("A command must last a positive whole number of ticks")
        command = np.asarray(action, dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("Expected two finite tray commands")
        request = np.clip(command[self._motor_order], -1, 1) * self._motor_sign * self._tilt
        total = 0.0
        for _ in range(ticks):
            total += self._tick(request)
            if on_tick is not None:
                on_tick()
        return total / ticks
