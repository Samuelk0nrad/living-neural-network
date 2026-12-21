"""Evaluation only. The learner sees two scrambled goal readings and sends two commands."""

import numpy as np

from ..life import Wiring
from ..worlds import Arm, Drone
from . import TICKS

SCENARIOS = ("arm", "delayed_arm", "raw_drone")


class Trial:
    """Run an existing lab body with the same seed and wiring as a fresh solo life."""

    def __init__(self, name: str, seed: int):
        if name not in SCENARIOS:
            raise ValueError(f"Unknown held-out scenario {name!r}")

        # Match life.live's first phase. Both arm conditions share every random draw.
        if name == "raw_drone":
            self._world = Drone(seed=seed * 1000, raw=True)
            sensor = "target"
        else:
            self._world = Arm(seed=seed * 1000)
            sensor = "eye"
        self._pending = np.zeros(2) if name == "delayed_arm" else None
        self._wiring = Wiring(seed, "#0")
        ports = self._world.ports()
        aliases = {port.name: self._wiring.outside(port).name for port in ports}
        self._sensor = aliases[sensor]
        (self._motor,) = (port for port in ports if port.kind == "actuator")
        self._command = aliases[self._motor.name]
        self._observation = self._read()

    def _read(self):
        offset = self._wiring.to_brain(self._world.sense())[self._sensor]
        offset.setflags(write=False)
        return offset

    @property
    def observation(self) -> np.ndarray:
        return self._observation

    @property
    def crashes(self) -> int:
        return getattr(self._world, "crashes", 0)

    def step(self, command: np.ndarray, *, on_tick=None) -> float:
        """Hold a command for one decision and average all native tick rewards."""
        command = np.asarray(command, dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("Expected two finite motor commands")
        if self._pending is not None:
            command, self._pending = self._pending, command.copy()
        # Wiring clips each element to [-1, 1] and reverses the motor scrambling.
        action = self._wiring.to_body({self._command: command}, [self._motor])
        if on_tick is None:
            reward = sum(self._world.step(action) for _ in range(TICKS))
        else:
            rewards = []
            for _ in range(TICKS):
                rewards.append(self._world.step(action))
                on_tick()
            reward = sum(rewards)
        self._observation = self._read()
        return reward / TICKS
