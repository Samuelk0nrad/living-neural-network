"""A planar drone that should hover at a target."""

from __future__ import annotations

import numpy as np

from ..api import Port
from .base import DT, World, closeness

MASS, INERTIA, ARM, GRAVITY = 1.0, 0.02, 0.2, 9.81
DRAG, SPIN_DRAG = 0.3, 0.5
MAX_TILT = 0.5  # rad, the steepest tilt the stick can ask for
ROTOR_MAX = 0.8 * MASS * GRAVITY  # thrust of one rotor at full power
SUBSTEPS = 4
DOWN_TICKS = 50


class Drone(World):
    """Two rotors, seen from the side. The target jumps to a new place every few seconds.

    By default the body has a flight controller, like real drones: the brain moves a
    stick (tilt, throttle) and a reflex loop turns that into rotor thrust. With
    `raw=True` the brain drives the two rotors directly and has to learn to stay
    upright by itself, which is far harder.
    """

    name = "drone"

    def __init__(self, seed=0, raw=False):
        super().__init__(seed)
        self.raw = raw
        self.time = 0.0
        self.down = 0
        self.crashes = 0
        self._launch()
        self._new_target()

    def _launch(self):
        self.pos = np.array([0.0, 1.5])
        self.vel = np.zeros(2)
        self.tilt = 0.0  # positive leans to the right
        self.spin = 0.0

    def _new_target(self):
        self.target = np.array([self.rng.uniform(-1.5, 1.5), self.rng.uniform(0.6, 2.4)])
        self.target_at = self.time + self.rng.uniform(8, 14)

    def ports(self):
        motor = Port("rotors", "actuator", 2) if self.raw else Port("stick", "actuator", 2)
        return [Port("imu", "sensor", 5), Port("target", "sensor", 2), Port("height", "sensor", 1), motor]

    def sense(self):
        return {
            "imu": np.array([np.sin(self.tilt), np.cos(self.tilt), self.spin / 5, *(self.vel / 3)]),
            "target": (self.target - self.pos) / 2,
            "height": np.array([self.pos[1] / 3]),
        }

    def _stick_to_thrust(self, tilt_wanted, thrust):
        """The flight controller: a reflex that turns a wanted tilt into rotor torque."""
        torque = INERTIA * (144.0 * (tilt_wanted - self.tilt) - 19.2 * self.spin)
        return thrust, torque

    def step(self, actions):
        self.time += DT
        if self.time >= self.target_at:
            self._new_target()
        if self.down:
            self.down -= 1
            if not self.down:
                self._launch()
            return -1.0

        for _ in range(SUBSTEPS):
            if self.raw:
                left, right = ROTOR_MAX * (np.clip(actions["rotors"], -1, 1) + 1) / 2
                thrust, torque = left + right, (left - right) * ARM
            else:
                stick = np.clip(actions["stick"], -1, 1)
                thrust = max(MASS * GRAVITY * (0.7 + 0.8 * stick[1]), 0.0)
                thrust, torque = self._stick_to_thrust(MAX_TILT * stick[0], thrust)
            h = DT / SUBSTEPS
            push = thrust / MASS * np.array([np.sin(self.tilt), np.cos(self.tilt)])
            self.vel += (push - [0.0, GRAVITY] - DRAG * self.vel) * h
            self.pos += self.vel * h
            self.spin += (torque / INERTIA - SPIN_DRAG * self.spin) * h
            self.tilt += self.spin * h

        crashed = self.pos[1] < 0.05 or self.pos[1] > 3.2 or abs(self.pos[0]) > 2.2 or abs(self.tilt) > 1.3
        if crashed:
            self.down = DOWN_TICKS
            self.crashes += 1
            return -1.0
        return closeness(np.linalg.norm(self.target - self.pos), 0.7)

    def expert(self):
        wanted = 4.0 * (self.target - self.pos) - 3.5 * self.vel  # acceleration
        tilt_wanted = float(np.clip(wanted[0] / GRAVITY, -MAX_TILT, MAX_TILT))
        thrust = MASS * (GRAVITY + wanted[1]) / max(np.cos(self.tilt), 0.5)
        if not self.raw:
            throttle = (thrust / (MASS * GRAVITY) - 0.7) / 0.8
            return {"stick": np.clip([tilt_wanted / MAX_TILT, throttle], -1, 1)}
        thrust = float(np.clip(thrust, 0.2 * ROTOR_MAX, 1.8 * ROTOR_MAX))
        _, torque = self._stick_to_thrust(tilt_wanted, thrust)
        left, right = thrust / 2 + torque / (2 * ARM), thrust / 2 - torque / (2 * ARM)
        return {"rotors": np.clip(2 * np.array([left, right]) / ROTOR_MAX - 1, -1, 1)}

    def tag(self):
        return int(self.down > 0)

    def view(self):
        return {"pos": self.pos.tolist(), "tilt": self.tilt, "target": self.target.tolist(), "down": self.down > 0}
