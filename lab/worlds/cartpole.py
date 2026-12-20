"""A cart that has to keep a pole standing."""

from __future__ import annotations

import numpy as np

from ..api import Port
from .base import DT, World

GRAVITY, CART, POLE, HALF_LENGTH, FORCE = 9.8, 1.0, 0.1, 0.5, 10.0
MAX_ANGLE, MAX_X = 0.6, 2.4
DOWN_TICKS = 50  # one second on the floor after every fall


class CartPole(World):
    """The classic balancing task (Barto, Sutton & Anderson 1983), without episodes.

    When the pole falls or the cart leaves the track it hurts for a second, then
    someone stands the pole up again. The brain is not told; it only feels it.
    """

    name = "cartpole"

    def __init__(self, seed=0):
        super().__init__(seed)
        self.down = 0
        self.falls = 0
        self._stand_up()

    def _stand_up(self):
        self.x = self.rng.uniform(-0.5, 0.5)
        self.v = 0.0
        self.angle = self.rng.uniform(-0.1, 0.1)
        self.spin = 0.0

    def ports(self):
        return [Port("pole", "sensor", 3), Port("cart", "sensor", 2), Port("push", "actuator", 1)]

    def sense(self):
        return {
            "pole": np.array([np.sin(self.angle), np.cos(self.angle), self.spin / 3]),
            "cart": np.array([self.x / MAX_X, self.v / 3]),
        }

    def step(self, actions):
        if self.down:
            self.down -= 1
            if not self.down:
                self._stand_up()
            return -1.0

        force = FORCE * float(actions["push"][0])
        total = CART + POLE
        sin, cos = np.sin(self.angle), np.cos(self.angle)
        temp = (force + POLE * HALF_LENGTH * self.spin**2 * sin) / total
        spin_acc = (GRAVITY * sin - cos * temp) / (HALF_LENGTH * (4 / 3 - POLE * cos**2 / total))
        acc = temp - POLE * HALF_LENGTH * spin_acc * cos / total
        self.v += acc * DT
        self.x += self.v * DT
        self.spin += spin_acc * DT
        self.angle += self.spin * DT

        if abs(self.angle) > MAX_ANGLE or abs(self.x) > MAX_X:
            self.down = DOWN_TICKS
            self.falls += 1
            return -1.0
        return 1.0 - 0.5 * (self.angle / MAX_ANGLE) ** 2 - 0.3 * (self.x / MAX_X) ** 2

    def expert(self):
        push = 3.0 * self.angle + 0.7 * self.spin + 0.1 * self.x + 0.2 * self.v
        return {"push": np.clip([push], -1, 1)}

    def tag(self):
        return int(self.down > 0)  # 1 while lying on the floor

    def view(self):
        return {"x": self.x, "angle": self.angle, "down": self.down > 0}
