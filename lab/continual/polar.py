"""An evaluation-only radial carriage on a rotating horizontal boom."""

from math import cos, expm1, pi, remainder, sin, tau

import numpy as np

from ..transfer import TICKS
from ..worlds.base import DT, closeness

MIN_RADIUS, MAX_RADIUS = 0.18, 0.95
SUBSTEPS = 5


class PolarArm:
    """One joint turns, the other slides. Both act on the same moving mass.

    The learner sees four scrambled scalars (offset and endpoint velocity)
    and issues two commands. No radius, angle, mass or wire labels are supplied.
    """

    motors = 2
    crashes = 0

    def __init__(self, seed):
        pose, wiring, physics = (np.random.default_rng([seed, 913, k]) for k in range(3))
        self.radius = pose.uniform(0.35, 0.75)
        self.angle = pose.uniform(-pi, pi)
        self.radial_speed = self.angular_speed = 0.0
        bearing = pose.uniform(-pi, pi)
        self.target = pose.uniform(0.23, 0.9) * np.array([cos(bearing), sin(bearing)])
        self._motor_order = wiring.permutation(2)
        self._motor_sign = wiring.choice((-1, 1), 2)
        self._read_order = wiring.permutation(4)
        self._read_sign = wiring.choice((-1, 1), 4)
        self.mass = physics.uniform(0.45, 0.9)
        self.inertia = physics.uniform(0.055, 0.12)
        self._gain = physics.uniform([2.0, 3.0], [3.8, 6.0])
        self._response = -expm1(-DT / SUBSTEPS / physics.uniform(0.02, 0.085))
        self._drive = np.zeros(2)
        self._damping = physics.uniform([0.45, 1.8], [0.8, 3.0])

    @property
    def hand(self):
        return self.radius * np.array([cos(self.angle), sin(self.angle)])

    @property
    def observation(self):
        unit = np.array([cos(self.angle), sin(self.angle)])
        tangent = np.array([-unit[1], unit[0]])
        speed = self.radial_speed * unit + self.radius * self.angular_speed * tangent
        values = np.concatenate((self.target - self.hand, speed))
        visible = values[self._read_order] * self._read_sign
        visible.setflags(write=False)
        return visible

    def _tick(self, requested):
        h = DT / SUBSTEPS
        for _ in range(SUBSTEPS):
            self._drive += self._response * (requested - self._drive)
            radius, speed, omega = self.radius, self.radial_speed, self.angular_speed
            torque, force = self._drive - self._damping * (omega, speed)
            moment = self.inertia + self.mass * radius**2
            # Advancing angular momentum keeps radial motion from inventing torque.
            momentum = moment * omega + h * torque
            self.radial_speed += h * (force / self.mass + radius * omega**2)
            free = radius + h * self.radial_speed
            self.radius = min(MAX_RADIUS, max(MIN_RADIUS, free))
            if self.radius != free:
                self.radial_speed = 0.0
            self.angular_speed = momentum / (self.inertia + self.mass * self.radius**2)
            self.angle = remainder(self.angle + h * self.angular_speed, tau)
        return closeness(np.linalg.norm(self.target - self.hand), 0.4)

    def step(self, action, *, on_tick=None, ticks=TICKS):
        if type(ticks) is not int or ticks < 1:
            raise ValueError("A command must last a positive whole number of ticks")
        command = np.asarray(action, dtype=float)
        if command.shape != (self.motors,) or not np.isfinite(command).all():
            raise ValueError("Expected two finite motor commands")
        requested = self._gain * self._motor_sign * np.clip(command[self._motor_order], -1, 1)
        rewards = []
        for _ in range(ticks):
            rewards.append(self._tick(requested))
            if on_tick is not None:
                on_tick()
        return sum(rewards) / ticks

    def view(self):
        return {"hand": self.hand.tolist(), "target": self.target.tolist(), "reach": MAX_RADIUS}
