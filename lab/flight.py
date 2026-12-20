"""Measure navigation and survival separately, outside the brain.

The flight score also rewards hovering. A flight observer only sees a world
after it has stepped and never supplies information to the controller.
"""

from __future__ import annotations

import numpy as np

from .worlds import DT


class Flight:
    """Collect a few counters once per tick, including the second half of a life."""

    def __init__(self, ticks: int):
        self.ticks = ticks
        self.n = 0
        self.air = self.late_air = self.streak = self.longest = 0
        self.crashes = self.targets = 0
        self.early_crashes = self.early_targets = 0
        self.approach = 0.0

    def __call__(self, tick, world, senses, actions, valence):
        late = tick >= self.ticks // 2
        if tick == self.ticks // 2:
            self.early_crashes = self.crashes
            self.early_targets = self.targets
        self.n += 1
        self.crashes, self.targets = int(world.crashes), int(world.reached)
        if world.down:
            self.streak = 0
            return
        self.air += 1
        self.streak += 1
        self.longest = max(self.streak, self.longest)
        if late:
            self.late_air += 1
            delta = world.target - world.pos
            distance = float(np.linalg.norm(delta))
            if distance > 1e-9:
                self.approach += float(world.vel @ delta) / distance

    def result(self) -> dict:
        if self.n != self.ticks:
            raise ValueError(f"Only observed {self.n} of {self.ticks} ticks")
        return {
            "targets": self.targets,
            "crashes": self.crashes,
            "airborne_min": self.air * DT / 60,
            "longest_flight_s": self.longest * DT,
            "last_half_targets": self.targets - self.early_targets,
            "last_half_crashes": self.crashes - self.early_crashes,
            "last_half_air_pct": 100 * self.late_air / (self.ticks - self.ticks // 2),
            "last_half_approach_m_s": self.approach / self.late_air if self.late_air else None,
        }
