"""Echo. If most readings shake, learn motion over a short stretch of commands.

Keep Steady's learner and its one-tick forecast running in the background. On
noisy streams a smaller model steers. It learns the result of a whole piece
of a plan from recent readings and commands and the average command over the
piece. A quicker fit can take over after a change. Each imagined future carries
its own fading traces, starting with the same real history. Only commands
actually sent go into the next lesson.

See research/branches/1.1.1-echo.md for the experiments.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .steady import LIMIT, Layout, RLS, Steady

TIMES = (.1, .4, 1.6)  # seconds in the fast, medium and slow traces
WARM = 100             # usable examples after a wiring change before taking over
QUIET = .15            # less jitter than this hands control back to Steady


class Noise:
    """Is there jitter across many wires and ports? Reconsider every 100 ticks."""

    def __init__(self, quiet=QUIET):
        if not 0 <= quiet <= .60:
            raise ValueError("the quiet threshold must be between zero and the entry threshold of 0.60")
        self.quiet = quiet
        self.block = []
        self.scores = deque(maxlen=5)
        self.score = 0.
        self.noisy = False
        self.live = None

    def add(self, z, zmask, ports):
        if self.live is None:
            self.live = zmask
        self.block.append(z)
        if len(self.block) < 100:
            return False
        changes = np.diff(self.block, axis=0)
        self.block.clear()

        # Independent noise on levels has second differences sqrt(3) times
        # as large as first differences. Smooth motion has a much smaller ratio.
        first = np.median(np.abs(changes), axis=0)
        second = np.median(np.abs(np.diff(changes, axis=0)), axis=0)
        shaky = (first > .002) & (second > 1.3 * (first + .0005))
        # One loud, many-wire device should not switch over the whole body.
        fraction = min(shaky[zmask].mean(), np.mean([shaky[sl].mean() for sl in ports]))
        self.scores.append(fraction)
        self.score = float(np.mean(self.scores))
        if len(self.scores) >= 3:
            self.noisy = self.score > (self.quiet if self.noisy else .60)

        # A silent sensor cannot teach motion. Hold its value fixed in plans
        # and protect the weights of its wires until the port sends news.
        live = zmask & np.any(changes != 0, axis=0)
        changed = not np.array_equal(self.live, live)
        self.live = live
        return changed


class TraceLayout(Layout):
    """Keep each feature's column when the plugboard grows.

    Each name starts with its kind, followed by every wire it depends on.
    """

    def channels(self, name):
        return name[1:]


class Motion:
    """Recursive least squares for a change over `stride` ticks, refitted every tick."""

    def __init__(self, dt, *, memory, prior, sensors, motors, cross, stride, skip, interpolate, short, margin):
        self.stride, self.skip = stride, skip
        self.sensors, self.motors, self.cross = sensors, motors, cross
        self.interpolate = interpolate
        self.rate = np.minimum(1., dt / np.array(TIMES))[:, None]
        self.block_rate = 1 - (1 - self.rate) ** stride
        self.weights = self.rate * (1 - self.rate) ** np.arange(stride - 1, -1, -1)
        self.progress = self.weights @ (np.arange(1, stride + 1) / stride)[:, None]
        self.layout = TraceLayout(None)
        self.fwd = RLS(np.exp(-dt / memory), prior, ridge=1., floor=1e-4, tidy=True)
        self.short = RLS(np.exp(-dt / short), prior, ridge=1., floor=1e-4, tidy=True) if short else None
        self.margin = margin
        self.prefer_short = False
        self.skipped = 0
        self.err = 0.

    def connect(self, zmask, umask):
        """Keep all learned weights. Start new traces across a gap in the stream."""
        nz, nu = len(zmask), len(umask)
        zs, us = [("z", i) for i in range(nz)], [("u", j) for j in range(nu)]
        names = [("1",)] + [("z", z) for z in zs] + [("u", u) for u in us]
        if self.sensors:
            names += [(t, z) for t in TIMES for z in zs]
        if self.motors:
            names += [("previous", u) for u in us] + [(t, u) for t in TIMES for u in us]
        if self.cross:
            names += [("cross", z, u) for z in zs for u in us]
        self.layout.resize(names)
        self.fwd.grow(nz, len(self.layout))
        if self.short:
            self.short.grow(nz, len(self.layout))
            self.advantage = np.zeros(nz)
            self.prefer_short = False
        self.outs = np.flatnonzero(zmask)
        self.zmask = zmask
        on = {zs[i] for i in self.outs} | {us[j] for j in np.flatnonzero(umask)}
        self.cols = self.layout.active(on)
        self.simple = len(self.cols) == len(names) and self.layout.order == names

        self.trace_z, self.trace_u = np.zeros((len(TIMES), nz)), np.zeros((len(TIMES), nu))
        self.history = deque(maxlen=self.stride)
        self.commands = deque(maxlen=self.stride)
        self.last_valence = None
        self.warm = self.pause = 0
        self.density = 1.

    def features(self, z, ez, eu, prev, u):
        """Single observation or a batch, in the same order as the names above."""
        shape = (*z.shape[:-1], -1)
        parts = [np.ones((*z.shape[:-1], 1)), z, u]
        if self.sensors:
            parts.append(ez.reshape(shape))
        if self.motors:
            parts.extend((prev, eu.reshape(shape)))
        if self.cross:
            x = ez[..., 0, :] if self.sensors else z
            a = eu[..., 0, :] if self.motors else u
            parts.append((x[..., :, None] * a[..., None, :]).reshape(shape))
        return np.concatenate(parts, axis=-1)

    def update(self, z, u, valence):
        """Observe z[t] and u[t-1]. Learn from the last complete stretch."""
        # Readings can shake even when the body has stopped. A feeling that
        # repeats to the last bit is a clue. Exclude windows around it, unless
        # repeats are so common this would leave too little data to learn from.
        if self.last_valence == valence:
            self.pause = self.skip
        self.last_valence = valence
        self.density += .005 * (float(self.pause == 0) - self.density)
        exclude = self.pause > 0 and self.density > .1
        self.pause = max(0, self.pause - 1)

        if not self.history:
            self.trace_z[:] = z
        else:
            self.commands.append(u)
        if len(self.history) == self.stride:
            if exclude:
                self.skipped += 1
            else:
                start, ez, eu, prev = self.history[0]
                command = np.mean(list(self.commands), axis=0)
                f = self.features(start, ez, eu, prev, command)
                if not self.simple:
                    f = f[self.layout.take]
                error = self.fwd.update(f, z - start, self.cols, self.outs)
                if self.short:
                    # Measure both predictions *before* each fit. A motor
                    # reversal may upset only one output. Use the recent
                    # fit while it has a clear advantage on any live wire.
                    ids = self.outs
                    rapid = self.short.update(f, z - start, self.cols, ids)
                    scale = .5 * (self.fwd.noise[ids] + self.short.noise[ids]) + self.fwd.floor
                    gain = np.clip((error**2 - rapid**2) / scale, -4., 4.)
                    self.advantage[ids] += .02 * (gain - self.advantage[ids])
                    threshold = self.margin * (.25 if self.prefer_short else 1.)
                    self.prefer_short = self.warm >= 500 and np.max(self.advantage[ids]) > threshold
                self.err += .01 * (np.mean(error**2) - self.err)
                self.warm += 1

        # Do not mutate the arrays that belong to previous observations.
        self.trace_z = self.trace_z + self.rate * (z - self.trace_z)
        self.trace_u = self.trace_u + self.rate * (u - self.trace_u)
        self.history.append((z, self.trace_z, self.trace_u, u))

    def imagine(self, plans):
        """Predict each endpoint. Advance copies, leaving real traces untouched."""
        start, ez, eu, prev = self.history[-1]
        z, ez, eu, prev = (np.broadcast_to(x, (len(plans), *x.shape)) for x in (start, ez, eu, prev))
        weights = (self.short if self.prefer_short else self.fwd).W.T
        model = weights if self.simple else self.layout.spread(weights, self.cols)
        r = self.block_rate
        for t in range(0, plans.shape[1], self.stride):
            block = plans[:, t : t + self.stride]
            u = block.mean(axis=1)
            dz = self.features(z, ez, eu, prev, u) @ model
            if block.shape[1] < self.stride:
                # A nonstandard horizon may end partway through the last piece.
                dz *= block.shape[1] / self.stride
            end = np.clip(z + dz * self.zmask, -LIMIT, LIMIT)
            if self.interpolate and block.shape[1] == self.stride:
                # Linear interpolation of the imagined readings, exact commands.
                ez = ez + r * (z[:, None, :] - ez) + self.progress * (end - z)[:, None, :]
                eu = eu + (self.weights @ block - r * eu)
                prev = block[:, -1]
            else:
                # Treat the endpoint reading and the mean command as held.
                ez = ez + r * (end[:, None, :] - ez)
                eu = eu + r * (u[:, None, :] - eu)
                prev = u
            z = end
            yield t, z


class Echo(Steady):
    def __init__(
        self,
        seed=0,
        memory=200.,  # seconds of examples for the usual fit
        short=20.,    # seconds for its quicker companion, 0 to disable it
        margin=.2,    # how much better the quick fit has to predict on one wire
        prior=.5,     # initial uncertainty of each forward weight
        stride=5,     # ticks per forecast
        extra=10,     # how long to imagine holding the last proposed command
        skip=10,      # ticks of lessons to omit after an exact repeat of the feeling
        sensors=True,
        motors=True,
        cross=True,
        gate=True,    # False tries the new model even on smooth vector readings
        quiet=QUIET,
        active=True,  # False leaves steering to Steady
        interpolate=False,
        **kw,
    ):
        super().__init__(seed, **kw)
        if stride <= 0 or memory <= 0 or prior <= 0 or margin <= 0 or short < 0 or extra < 0 or skip < 0:
            raise ValueError("expected positive stride, memory, prior and margin, nonnegative short, extra and skip")
        self.motion_options = dict(
            memory=memory, prior=prior, sensors=sensors, motors=motors, cross=cross,
            stride=stride, skip=skip, interpolate=interpolate, short=short, margin=margin,
        )
        self.extra = extra
        if extra:
            # Discount a plan that holds its last command a little longer.
            # Keep the sum of weights unchanged, and thus the same temperature.
            starts = np.arange(0, self.H + extra, stride)
            w = self.gamma ** starts
            full, part = divmod(self.H, stride)
            budget = w[:full].sum() * stride + (part * w[full] if part else 0.)
            w[-1] *= (self.H + extra - starts[-1]) / stride
            self.discounts = w * (budget / w.sum())
        self.gate, self.enabled = gate, active
        self.motion = None
        self.noise = Noise(quiet)
        self.engaged = False
        self.vectors = []
        self.log.update(echo=0., jitter=0., peak_jitter=0., echo_err=0., echo_skips=0., echo_short=0., echo_entries=0.)
        self.act = self.ticks = self.rapid = 0

    def _replug(self):
        super()._replug()
        self.noise = Noise(self.noise.quiet)
        self.engaged = False
        ports = self.board.plugged("sensor")
        self.vectors = [self.board.slots[p.name] for p in ports] if all(p.modality == "vector" for p in ports) else []

    def step(self, senses, valence, dt):
        self.dt, self.feedback = dt, valence
        if not self.board.ports:  # no device has ever appeared
            self.prediction = {}
            return {}
        return super().step(senses, valence, dt)

    def _plan(self, z, d, zmask, umask, fcols, vcols):
        self.ticks += 1
        if self.enabled and self.vectors and umask.any():
            changed = self.noise.add(z, zmask, self.vectors)
            self.log["jitter"] = self.noise.score
            self.log["peak_jitter"] = max(self.log["peak_jitter"], self.noise.score)
            use = (self.noise.noisy or not self.gate) and self.noise.live.any()
            if use:
                if self.motion is None:
                    self.motion = Motion(self.dt, **self.motion_options)
                if not self.engaged:
                    self.log["echo_entries"] += 1
                if not self.engaged or changed:
                    self.motion.connect(self.noise.live, umask)
                self.motion.update(z, self.last_u, self.feedback)
                self.log["echo_err"] = self.motion.err
                self.log["echo_skips"] = self.motion.skipped
            self.engaged = use
        action = super()._plan(z, d, zmask, umask, fcols, vcols)
        self.log["echo"] = self.act / self.ticks
        self.log["echo_short"] = self.rapid / self.ticks
        return action

    def _imagine(self, z, d, plans, zmask, fcols, vcols):
        if not self.engaged or self.motion.warm < WARM:
            return super()._imagine(z, d, plans, zmask, fcols, vcols)
        self.act += 1
        self.rapid += int(self.motion.prefer_short)
        wv = self.val_layout.spread(self.val.W[0], vcols)
        self.log["wv_norm"] = float(np.linalg.norm(wv))
        low, high = self.felt if self.clip else (-np.inf, np.inf)
        if self.extra:
            tail = np.repeat(plans[:, -1:], self.extra, axis=1)
            plans = np.concatenate((plans, tail), axis=1)
        score = np.zeros(len(plans))
        for t, end in self.motion.imagine(plans):
            feeling = np.clip(self.basis(end) @ wv, low, high)
            if self.extra:
                score += self.discounts[t // self.motion.stride] * feeling
            else:
                score += self.gamma ** t * feeling * min(self.motion.stride, self.H - t)
        return score


BRAIN = Echo
