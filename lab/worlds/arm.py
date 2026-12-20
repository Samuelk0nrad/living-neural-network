"""A two-joint arm that reaches for targets."""

from __future__ import annotations

import numpy as np

from ..api import Port
from .base import DT, World, closeness

JOINT_SPEED = 2.5  # rad/s at full command
LAG = 0.1  # seconds the joints need to follow a command
LIMITS = np.array([[-2.5, 2.5], [0.2, 2.8]])


class Arm(World):
    """A shoulder and an elbow in a plane. The target moves to a new reachable spot every few seconds.

    The brain commands joint speeds and sees its joint angles and where the target
    is relative to the hand. `grow` makes the forearm longer, like picking up a tool.
    """

    name = "arm"

    def __init__(self, seed=0):
        super().__init__(seed)
        self.lengths = np.array([0.5, 0.5])
        self.angles = np.array([0.5, 1.5])
        self.speeds = np.zeros(2)
        self.time = 0.0
        self._new_target()

    def _reach(self, angles):
        a, b = angles[0], angles[0] + angles[1]
        return self.lengths[0] * np.array([np.cos(a), np.sin(a)]) + self.lengths[1] * np.array([np.cos(b), np.sin(b)])

    def _new_target(self):
        self.target = self._reach(self.rng.uniform(LIMITS[:, 0], LIMITS[:, 1]))
        self.target_at = self.time + self.rng.uniform(6, 10)

    def ports(self):
        return [Port("joints", "sensor", 6), Port("eye", "sensor", 2), Port("muscles", "actuator", 2)]

    def sense(self):
        return {
            "joints": np.concatenate([np.sin(self.angles), np.cos(self.angles), self.speeds / JOINT_SPEED]),
            "eye": self.target - self._reach(self.angles),
        }

    def step(self, actions):
        self.time += DT
        if self.time >= self.target_at:
            self._new_target()
        command = JOINT_SPEED * np.clip(actions["muscles"], -1, 1)
        self.speeds += (command - self.speeds) * DT / LAG
        self.angles += self.speeds * DT
        stopped = (self.angles < LIMITS[:, 0]) | (self.angles > LIMITS[:, 1])
        self.angles = np.clip(self.angles, LIMITS[:, 0], LIMITS[:, 1])
        self.speeds[stopped] = 0.0
        return closeness(np.linalg.norm(self.target - self._reach(self.angles)), 0.4)

    def expert(self):
        a, b = self.angles[0], self.angles[0] + self.angles[1]
        l1, l2 = self.lengths
        jacobian = np.array(
            [
                [-l1 * np.sin(a) - l2 * np.sin(b), -l2 * np.sin(b)],
                [l1 * np.cos(a) + l2 * np.cos(b), l2 * np.cos(b)],
            ]
        )
        offset = self.target - self._reach(self.angles)
        speeds = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.01 * np.eye(2), 8.0 * offset)
        return {"muscles": np.clip(speeds / JOINT_SPEED, -1, 1)}

    def event(self, name):
        if name != "grow":
            super().event(name)
        self.lengths = np.array([0.5, 0.7])
        self._new_target()

    def view(self):
        elbow = self.lengths[0] * np.array([np.cos(self.angles[0]), np.sin(self.angles[0])])
        return {"elbow": elbow.tolist(), "hand": self._reach(self.angles).tolist(), "target": self.target.tolist()}
