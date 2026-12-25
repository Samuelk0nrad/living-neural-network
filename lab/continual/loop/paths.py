"""One cell with an additional, exchangeable axis for simultaneous proposals."""

import numpy as np

from .policy import Stream, softmax


class Paths(Stream):
    """Attention and motor readout use the same projection across every path.

    The hypothesis dimension is folded into the sensor dimension. Every
    recurrent update can attend to all other paths. No ranking or search
    routine chooses which proposed command wins.
    """

    def __init__(self, weights, sensors, motors, seeds, paths):
        if type(paths) is not int or paths < 1 or not weights.attention:
            raise ValueError("Paths requires attention and a positive path count")
        super().__init__(weights, sensors * paths, motors, seeds)
        self.paths, self.sensors = paths, sensors
        self.extra_rng = [[np.random.default_rng([s, 121311, k]) for k in range(1, paths)] for s in seeds]

    def _draw(self, noise):
        b, m = self.u.shape
        if noise is None:
            noise = np.empty((b, self.paths, m), np.float32)
            noise[:, 0] = super()._draw(None)
            for i, group in enumerate(self.extra_rng):
                for k, rng in enumerate(group, 1):
                    noise[i, k] = rng.uniform(-1, 1, m)
        else:
            noise = np.asarray(noise, np.float32)
            if noise.shape != (b, self.paths, m) or not np.isfinite(noise).all():
                raise ValueError("Expected one finite draw per motor and path")
        return np.repeat(noise, self.sensors, axis=1)

    def inputs(self, x):
        x = np.asarray(x)
        if x.ndim != 2 or x.shape[1] != self.sensors:
            raise ValueError("Wrong number of physical readings")
        return np.tile(x, (1, self.paths))

    def receive(self, observation, reward, **kwargs):
        return super().receive(self.inputs(observation), reward, **kwargs)

    def update(self, observation, reward, rows, *, elapsed):
        return super().update(self.inputs(observation), reward, rows, elapsed=elapsed)

    def candidates(self, rows=slice(None)):
        if self.x is None:
            raise RuntimeError("Read sensors before testing hypotheses")
        out = self.out[rows]
        b, _, m, w = out.shape
        branch = self.net.motor(out.reshape(b * self.paths, self.sensors, m, w))
        return branch.reshape(b, self.paths, m)

    def influence(self):
        # This is the mass assigned by the real attention readout. A
        # candidate can matter through other features too.
        return softmax(self.out[..., 7], 1).reshape(len(self.u), self.paths, self.sensors, -1).sum(2)

    def alternatives(self, rows=slice(None)):
        commands = self.candidates(rows)
        state, out = self._trial(np.repeat(commands, self.sensors, axis=1), rows)
        point = out[..., 2].reshape(len(commands), self.paths, -1).mean(-1)
        return state, out, self.r[rows, None] + point / 5

    def revise(self, rows=slice(None)):
        state, out, _ = self.alternatives(rows)
        self.h[rows], self.out[rows] = state, out
        self.calls[rows] += 1
        self.proposal[rows] = self.net.motor(out)
        return self.proposal.copy()
