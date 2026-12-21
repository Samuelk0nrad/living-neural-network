"""All visible channels of a public solo life, without port labels or boundaries."""

import numpy as np

from ..life import Wiring
from ..transfer import TICKS
from ..worlds import WORLDS

PUBLIC = ("arm", "raw_drone", "cartpole", "tracker", "quad")


class Wired:
    """Keep the original world and cable. Shuffle scalar channels across ports."""

    def __init__(self, name: str, seed: int):
        if name not in PUBLIC:
            raise ValueError(f"Unknown public body {name!r}")
        world, options = ("drone", {"raw": True}) if name == "raw_drone" else (name, {})
        self._world = WORLDS[world](seed=seed * 1000, **options)
        self._wiring = Wiring(seed, "#0")
        ports = self._world.ports()
        sensors = [port for port in ports if port.kind == "sensor"]
        self._actuators = [port for port in ports if port.kind == "actuator"]
        self._sensors = [self._wiring.outside(port).name for port in sensors]
        self.motors = sum(port.size for port in self._actuators)

        # Both permutations map anonymous indices to the flattened lab order.
        # Sending commands back through the cable requires the inverse map.
        self._order = np.random.default_rng([seed, 87]).permutation(sum(p.size for p in sensors))
        inverse = np.random.default_rng([seed, 88]).permutation(self.motors).argsort()
        self._commands = {}
        start = 0
        for port in self._actuators:
            self._commands[self._wiring.outside(port).name] = inverse[start : start + port.size]
            start += port.size
        self._observation = self._flatten(self._world.sense())

    def _flatten(self, senses):
        visible = self._wiring.to_brain(senses)
        return np.concatenate([visible[alias] for alias in self._sensors])[self._order]

    @property
    def observation(self) -> np.ndarray:
        # NumPy deepcopy makes arrays writable again, including on paused forks.
        self._observation.setflags(write=False)
        return self._observation.view()

    @property
    def crashes(self) -> int:
        return getattr(self._world, "crashes", 0) + getattr(self._world, "falls", 0)

    def step(self, action: np.ndarray, *, on_tick=None, ticks=TICKS) -> float:
        """Hold one command, following the solo life's step/sense cadence exactly."""
        if type(ticks) is not int or ticks < 1:
            raise ValueError("A command must last a positive whole number of ticks")
        action = np.asarray(action, dtype=float)
        if action.shape != (self.motors,) or not np.isfinite(action).all():
            raise ValueError(f"Expected {self.motors} finite motor commands")
        commands = {alias: action[indices] for alias, indices in self._commands.items()}
        reward = 0.0
        for _ in range(ticks):
            bounded = self._wiring.to_body(commands, self._actuators)
            reward += self._world.step(bounded)
            senses = self._world.sense()
            if on_tick is not None:
                on_tick()
        self._observation = self._flatten(senses)
        return float(reward / ticks)
