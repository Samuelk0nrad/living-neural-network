"""Use the mean of four physical tick rewards for both training and reported feedback."""

import numpy as np

from .. import worlds
from . import scenes


class _Batch(worlds.Batch):
    """Observe intermediate physical readings without changing the actuator or delay queue."""

    _samples = None

    def trajectory(self, commands):
        self._samples = []
        try:
            self.step(commands)
            # Batch.step already computed the final observation. Only the first
            # two channels participate in the generated objective.
            return np.stack((*self._samples, self.observation[:, :2]))
        finally:
            self._samples = None

    def _tick(self, requested):
        super()._tick(requested)
        if self._samples is not None and len(self._samples) < self.ticks - 1:
            self._samples.append(self._read()[:, :2])


class Scene(scenes.Scene):
    """Keep the original event, observation, feedback corruption and fork semantics."""

    batch = _Batch

    def _samples(self, action):
        return self.body.trajectory(action)
