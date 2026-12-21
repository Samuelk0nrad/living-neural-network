"""Evaluation only. A freely pivoting arm carries a motorized reaction wheel."""

from math import cos, sin

import numpy as np

from ..transfer import TICKS
from ..worlds.base import DT

HEIGHT = 0.8
GRAVITY = 9.81
SUBSTEPS = 4


class Wheel:
    """Angle is measured from upright. The wheel turns relative to the arm.

    Both angles are continuous. There are no stops, falls that trigger a
    reset, or external motors at the pivot.
    """

    motors = 1
    crashes = 0

    def __init__(self, seed):
        pose, wiring, physics = (np.random.default_rng([seed, 1861, k]) for k in range(3))
        self.angle = float(pose.choice((-1, 1)) * pose.uniform(0.03, 0.08))
        self.velocity = self.rotation = self.wheel_speed = 0.0
        self.length = float(physics.uniform(0.36, 0.52))
        self.radius = float(physics.uniform(0.095, 0.135))
        arm = float(physics.uniform(0.16, 0.28))
        wheel = float(physics.uniform(0.20, 0.32))
        # A uniform rod and the orbit of the disk's center. The rotation of
        # the disk about its own axle contributes a separate kinetic term.
        self.inertia = (arm / 3 + wheel) * self.length**2
        self.rotor_inertia = 0.5 * wheel * self.radius**2
        self.gravity_torque = (arm / 2 + wheel) * self.length * GRAVITY
        self.friction = float(physics.uniform(0.006, 0.012))
        self.stall = float(physics.uniform(0.35, 0.55))
        self.free_speed = float(physics.uniform(50, 90))
        self._motor = int(wiring.choice((-1, 1)))
        self._order = wiring.permutation(3)
        self._sign = wiring.choice((-1, 1), 3)

    @property
    def observation(self):
        readings = np.array([sin(self.angle), self.velocity / 10, self.wheel_speed / 100])
        cables = self._sign * readings[self._order]
        cables.setflags(write=False)
        return cables

    def _accelerations(self, angle, velocity, speed, voltage):
        # Back EMF depends on shaft speed relative to the motor housing.
        torque = self.stall * (voltage - speed / self.free_speed)
        external = self.gravity_torque * sin(angle) - self.friction * velocity
        arm = (external - torque) / self.inertia
        # Disk acceleration in the world is torque / rotor_inertia.
        return arm, torque / self.rotor_inertia - arm

    def _advance(self, voltage, h):
        """One simultaneous fourth-order Runge–Kutta step at fixed voltage."""
        q, v, w = self.angle, self.velocity, self.wheel_speed
        half = h / 2
        a1, b1 = self._accelerations(q, v, w, voltage)
        v2, w2 = v + half * a1, w + half * b1
        a2, b2 = self._accelerations(q + half * v, v2, w2, voltage)
        v3, w3 = v + half * a2, w + half * b2
        a3, b3 = self._accelerations(q + half * v2, v3, w3, voltage)
        v4, w4 = v + h * a3, w + h * b3
        a4, b4 = self._accelerations(q + h * v3, v4, w4, voltage)
        self.angle += h / 6 * (v + 2 * v2 + 2 * v3 + v4)
        self.velocity += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        self.rotation += h / 6 * (w + 2 * w2 + 2 * w3 + w4)
        self.wheel_speed += h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)

    def step(self, action, *, on_tick=None, ticks=TICKS):
        if type(ticks) is not int or ticks < 1:
            raise ValueError("A command must last a positive whole number of ticks")
        command = np.asarray(action, dtype=float)
        if command.shape != (1,) or not np.isfinite(command).all():
            raise ValueError("Expected one finite wheel command")
        voltage = self._motor * float(np.clip(command[0], -1, 1))
        total = 0.0
        for _ in range(ticks):
            for _ in range(SUBSTEPS):
                self._advance(voltage, DT / SUBSTEPS)
            total += cos(self.angle)
            if on_tick is not None:
                on_tick()
        return total / ticks

    def view(self):
        return {
            "pivot": [0.0, 0.0, HEIGHT],
            "hub": [self.length * sin(self.angle), 0.0, HEIGHT + self.length * cos(self.angle)],
            "target": [0.0, 0.0, HEIGHT + self.length],
            "length": self.length,
            "radius": self.radius,
            "angle": self.angle,
            "velocity": self.velocity,
            "wheelSpeed": self.wheel_speed,
            "rotation": self.rotation,
        }
