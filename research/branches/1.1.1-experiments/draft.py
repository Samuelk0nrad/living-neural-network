"""Echo, a planner that also learns a compact model with memory on noisy streams."""

from __future__ import annotations

import numpy as np

from lab.brains.steady import LIMIT, RLS, Steady


class Motion:
    """A forward model with fading traces of measured readings and actual commands."""

    def __init__(self, nz, nu, dt, memory, prior, sensors, motors, cross, stride=1, taps=1, skip=True, value_delay=0):
        self.nz, self.nu, self.dt, self.stride = nz, nu, dt, stride
        self.sensors, self.motors, self.cross, self.taps, self.skip = sensors, motors, cross, taps, skip
        self.rate = np.minimum(1., dt / np.array([.1, .4, 1.6]))[:, None]
        self.fwd = RLS(np.exp(-dt / memory), prior, ridge=1., floor=1e-4)
        self.trace_z, self.trace_u = np.zeros((3, nz)), np.zeros((3, nu))
        self.earlier = np.zeros((taps, nu))
        self.now = np.zeros(nz)
        n = len(self.features(self.now, self.trace_z, self.trace_u, self.earlier, np.zeros(nu)))
        self.cols, self.outs = np.arange(n), np.arange(nz)
        self.fwd.grow(nz, n)
        self.warm = self.seen = self.repeated = self.skipped = 0
        self.last_valence = None
        self.pause = 0
        self.history = []
        self.err = 0.

    def features(self, z, ez, eu, prev, u):
        shape = (*z.shape[:-1], -1)
        features = [np.ones((*z.shape[:-1], 1)), z, u]
        if self.sensors:
            features.append(ez.reshape(shape))
        if self.motors:
            features.extend((prev.reshape(shape), eu.reshape(shape)))
        if self.cross:
            x = ez[..., 0, :] if self.sensors else z
            a = eu[..., 0, :] if self.motors else u
            features.append((x[..., :, None] * a[..., None, :]).reshape(shape))
        return np.concatenate(features, axis=-1)

    def update(self, z, u, valence):
        self.seen += 1
        self.repeated = self.repeated + 1 if self.last_valence == valence else 0
        self.last_valence = valence
        if self.repeated:
            self.pause = int(self.skip)
        invalid = self.pause > 0
        self.pause = max(0, self.pause - 1)
        if self.history:
            self.history[-1][-1] = u
        if len(self.history) == self.stride:
            old_z, ez, eu, prev, first = self.history[0]
            if not invalid:
                command = first if self.stride == 1 else np.mean([s[-1] for s in self.history], axis=0)
                f = self.features(old_z, ez, eu, prev, command)
                err = self.fwd.update(f, z - old_z, self.cols, self.outs)
                self.err += .01 * (np.mean(err**2) - self.err)
                self.warm += 1
            else:
                self.skipped += 1
            self.history.pop(0)
        if self.seen == 1:
            self.trace_z[:] = z
        self.now = z
        self.trace_z = self.trace_z + self.rate * (z - self.trace_z)
        self.trace_u = self.trace_u + self.rate * (u - self.trace_u)
        self.earlier = np.concatenate((u[None], self.earlier[:-1]))
        self.history.append([z, self.trace_z, self.trace_u, self.earlier, None])

    def predict(self, u):
        return self.now + self.fwd.W @ self.features(self.now, self.trace_z, self.trace_u, self.earlier, u)

    def imagine(self, plans):
        """One independent copy of the traces per plan."""
        k = len(plans)
        z, ez, eu, prev = (np.broadcast_to(x, (k, *x.shape)) for x in
                            (self.now, self.trace_z, self.trace_u, self.earlier))
        r = 1 - (1 - self.rate) ** self.stride
        for t in range(0, plans.shape[1], self.stride):
            u = plans[:, t] if self.stride == 1 else plans[:, t:t+self.stride].mean(1)
            dz = self.features(z, ez, eu, prev, u) @ self.fwd.W.T
            z = np.clip(z + dz, -LIMIT, LIMIT)
            if self.sensors:
                ez = ez + r * (z[:, None, :] - ez)
            if self.motors:
                eu = eu + r * (u[:, None, :] - eu)
                prev = np.concatenate([u[:, None, :], prev[:, :-1]], axis=1)
            yield t, z


class Echo(Steady):
    model = Motion

    def __init__(self, seed=0, memory=200., prior=.5, sensors=True, motors=True, cross=True, stride=1, taps=1,
                 skip=True, gate=True, active=True, **kw):
        super().__init__(seed, **kw)
        self.kw = dict(memory=memory, prior=prior, sensors=sensors, motors=motors, cross=cross,
                       stride=stride, taps=taps, skip=skip)
        self.gate, self.enabled = gate, active
        self.motion = None
        self.sensor_block, self.jitter = [], []
        self.log.update(echo=0., jitter=0., echo_err=0., echo_skips=0.)
        self.act = self.ticks = 0

    def _replug(self):
        super()._replug()
        self.sensor_block, self.jitter = [], []
        self.motion = None

    def step(self, senses, valence, dt):
        self.dt, self.v = dt, valence
        out = super().step(senses, valence, dt)
        if self.motion is not None and self.motion.warm >= 100 and self.motion.stride == 1:
            y = self.motion.predict(self.last_u)
            self.prediction = {p.name: y[self.board.slots[p.name]] for p in self.board.plugged("sensor")}
        return out

    def _plan(self, z, d, zmask, umask, fcols, vcols):
        self.sensor_block.append(z[zmask])
        if len(self.sensor_block) >= 100:
            changes = np.diff(self.sensor_block, axis=0)
            d1 = np.median(np.abs(changes), axis=0)
            d2 = np.median(np.abs(np.diff(changes, axis=0)), axis=0)
            noisy = (d1 > .002) & (d2 > 1.3 * (d1 + .0005))
            self.jitter = (self.jitter + [np.mean(noisy) if len(d1) else 0.])[-5:]
            self.log["jitter"] = float(np.mean(self.jitter))
            self.sensor_block = []
        noisy = not self.gate or len(self.jitter) >= 3 and self.log["jitter"] > .52
        if self.motion is None and noisy and self.enabled and zmask.any() and umask.any():
            self.motion = self.model(len(z), len(umask), self.dt, **self.kw)
        if self.motion is not None:
            self.motion.update(z, self.last_u, self.v)
            self.log["echo_err"] = self.motion.err
            self.log["echo_skips"] = self.motion.skipped
        self.ticks += 1
        return super()._plan(z, d, zmask, umask, fcols, vcols)

    def _imagine(self, z, d, plans, zmask, fcols, vcols):
        if self.motion is None or self.motion.warm < 100:
            return super()._imagine(z, d, plans, zmask, fcols, vcols)
        self.act += 1
        self.log["echo"] = self.act / self.ticks
        wv = self.val_layout.spread(self.val.W[0], vcols)
        self.log["wv_norm"] = float(np.linalg.norm(wv))
        low, high = self.felt
        score = np.zeros(len(plans))
        for t, z in self.motion.imagine(plans):
            score += self.gamma ** t * np.clip(self.basis(z) @ wv, low, high) * self.motion.stride
        return score


BRAIN = Echo
