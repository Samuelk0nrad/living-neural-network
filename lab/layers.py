"""Layers: brains that wrap another brain.

A layer sits between the body and an inner brain. It can change what the inner brain
senses (turn a picture into a few numbers, fill in a sensor that went blind) and what
its commands do (hold the body steady underneath them). A layer is itself a brain, so
layers stack, and each one can be measured alone on top of the same inner brain:

    Senses(seed, inner=Reflex(seed, inner="planner"))

A layer follows the same rules as every brain (see lab/README.md): no knowledge of the
worlds, one set of numbers, it lives and learns all the time, honest randomness.
"""

from __future__ import annotations

import zlib

import numpy as np

from .api import Brain, Port
from .brains import load


class Layer(Brain):
    """A brain around another brain. As it stands it changes nothing.

    Subclasses override what they need:
      - `attach` / `detach`: show the inner brain other ports than the body has (a
        picture port becomes a small vector port);
      - `step`: change the senses on the way in and the commands on the way out;
      - `prediction`: only if the inner brain sees other senses than the body sends.

    `inner` is the inner brain: a spec such as "planner" or "planner:horizon=30", or a
    brain that already exists. It gets the same seed, so a layer that changes nothing
    behaves exactly like its inner brain. The layer's own random numbers come from
    `self.rng`, a stream of its own.
    """

    def __init__(self, seed: int = 0, inner: str | Brain = "planner"):
        super().__init__(seed)
        self.rng = np.random.default_rng([seed, zlib.crc32(type(self).__name__.encode())])
        self.inner: Brain = load(inner)(seed) if isinstance(inner, str) else inner

    def attach(self, port: Port) -> None:
        self.inner.attach(port)

    def detach(self, name: str) -> None:
        self.inner.detach(name)

    def step(self, senses, valence, dt):
        return self.inner.step(senses, valence, dt)

    @property
    def prediction(self):
        """The inner brain's forecast, for the senses that pass through unchanged."""
        return self.inner.prediction

    def stats(self):
        return self.inner.stats()
