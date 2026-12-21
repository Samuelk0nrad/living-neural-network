"""Evaluation only. Two open tanks with lagged pumps and a shared bottom port."""

from math import copysign, hypot, sqrt

import numpy as np

from ..transfer import TICKS
from ..worlds.base import DT, closeness

HEIGHT = 1.0
SWAP_TICK = 500
SCALE = 0.5


class Tanks:
    """Commands move water to and from an external reservoir. Positive port
    discharge moves water from the left tank to the right tank. The two
    target levels trade places once, immediately after the first ten seconds.
    """

    motors = 2
    crashes = 0

    def __init__(self, seed):
        pose, wiring, physics = (np.random.default_rng([seed, 1823, k]) for k in range(3))
        self.levels = pose.permutation([pose.uniform(0.35, 0.48), pose.uniform(0.52, 0.65)])
        self.target = pose.permutation([pose.uniform(0.20, 0.32), pose.uniform(0.68, 0.80)])
        self.areas = physics.uniform(0.08, 0.12, 2)  # m²
        self._port = float(physics.uniform(0.003, 0.006))  # m³/s at one metre of head
        self._capacity = physics.uniform(0.032, 0.048, 2)  # m³/s
        self._lag = physics.uniform(0.08, 0.24, 2)  # seconds
        self._response = -np.expm1(-DT / self._lag)
        self._pumps = np.zeros(2)
        self._motor_order = wiring.permutation(2)
        self._motor_sign = wiring.choice((-1, 1), 2)
        self._sensor_order = wiring.permutation(2)
        self._sensor_sign = wiring.choice((-1, 1), 2)
        self._ticks = 0

    @property
    def observation(self):
        values = (self.target - self.levels)[self._sensor_order] * self._sensor_sign
        values.setflags(write=False)
        return values

    @property
    def flow(self):
        difference = self.levels[0] - self.levels[1]
        return copysign(self._port * sqrt(abs(difference)), difference)

    def _discharge(self, head, slope):
        # Solve q = K sqrt(head - slope*q) at the end of the tick. The
        # rationalized root stays accurate as the two levels approach equality.
        b = self._port * slope
        return 2 * self._port * head / (sqrt(b * b + 4 * head) + b)

    def _exchange(self, proposed):
        """Conserve exchanged volume. Overflow returns to the reservoir and
        an empty tank can only supply as much water as it receives.
        """
        high = int(proposed[1] > proposed[0])
        low = 1 - high
        x, y = proposed[high], proposed[low]
        if x <= 0 or y >= HEIGHT:
            self.levels.fill(0.0 if x <= 0 else HEIGHT)
            return
        a = DT / self.areas[high]
        b = DT / self.areas[low]
        # The effective head is min(x - a*q, HEIGHT) - max(y + b*q, 0).
        # Solve the possible limiting cases, with both levels free first.
        q = self._discharge(x - y, a + b)
        if x > HEIGHT:
            q = min(q, self._discharge(HEIGHT - y, b))
        if y < 0:
            q = min(q, self._discharge(x, a))
        q = min(q, self._port)  # at most one metre of head
        self.levels[high] = min(HEIGHT, x - a * q)
        self.levels[low] = max(0.0, y + b * q)

    def step(self, action, *, on_tick=None, ticks=TICKS):
        if type(ticks) is not int or ticks < 1:
            raise ValueError("A command must last a positive whole number of ticks")
        command = np.asarray(action, dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("Expected two finite pump commands")
        request = np.clip(command[self._motor_order], -1, 1) * self._motor_sign * self._capacity
        total = 0.0
        for _ in range(ticks):
            # Integrate each first-order pump exactly for the held command.
            change = (request - self._pumps) * self._response
            volume = request * DT - self._lag * change
            self._pumps += change
            self._exchange(self.levels + volume / self.areas)
            total += closeness(hypot(*(self.target - self.levels)), SCALE)
            self._ticks += 1
            if self._ticks == SWAP_TICK:
                # Score the interval that just ended before exposing the new goal.
                self.target = self.target[::-1].copy()
            if on_tick is not None:
                on_tick()
        return total / ticks

    def view(self):
        return {
            "levels": self.levels.tolist(),
            "target": self.target.tolist(),
            "areas": self.areas.tolist(),
            "flow": self.flow,
        }
