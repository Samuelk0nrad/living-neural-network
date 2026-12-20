"""What every simulated body has in common."""

from __future__ import annotations

import numpy as np

from ..api import Port

DT = 0.02  # one control tick: 50 per simulated second


def closeness(distance: float, scale: float) -> float:
    """A feeling for being near a goal: +1 on it, 0 around `scale / 2` away, -1 far away."""
    return float(1.0 - 2.0 * np.tanh(distance / scale))


class World:
    """A simulated body in a simulated place. It never ends and is never reset from outside."""

    name = "world"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def ports(self) -> list[Port]:
        """The sensors and actuators this body has right now."""
        raise NotImplementedError

    def sense(self) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def step(self, actions: dict[str, np.ndarray]) -> float:
        """Advance one tick with the given motor commands and return the valence."""
        raise NotImplementedError

    def expert(self) -> dict[str, np.ndarray]:
        """A hand-written controller that sees the true state: the reference for a score of 1."""
        raise NotImplementedError

    def event(self, name: str) -> None:
        """Change the body or the world mid-life."""
        raise ValueError(f"{self.name} has no event {name!r}")

    def tag(self) -> int:
        """A label for the current tick, for scores that only count some moments."""
        return 0

    def view(self) -> dict:
        """Everything a viewer needs to draw the current moment."""
        return {}
