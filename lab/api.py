"""The contract between a brain and a body."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Port:
    """One plug: a sensor the brain reads, or an actuator it drives."""

    name: str
    kind: str  # "sensor" or "actuator"
    size: int
    modality: str = "vector"  # "vector", "image" or "audio"
    shape: tuple[int, ...] = ()  # layout of image or audio data, which still arrives flat


class Brain:
    """Base class for every brain in the lab.

    A brain is created once and then lives: `step` is called 50 times per simulated
    second for its whole life, ports come and go at any moment, and nothing resets it
    or tells it which world it is in.
    """

    # Optional: what the brain expects `senses` to be at the next step, per sensor name.
    prediction: dict[str, np.ndarray] | None = None

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def attach(self, port: Port) -> None:
        raise NotImplementedError

    def detach(self, name: str) -> None:
        raise NotImplementedError

    def step(self, senses: dict[str, np.ndarray], valence: float, dt: float) -> dict[str, np.ndarray]:
        """Take the current senses and the body's feeling, return a command in [-1, 1] per actuator."""
        raise NotImplementedError

    def stats(self) -> dict[str, float]:
        """Numbers worth watching (optional)."""
        return {}
