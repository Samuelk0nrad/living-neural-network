"""Belief: a layer that hands the inner brain its own estimate of every sense.

The inner brain does not see the raw readings. It sees a belief per wire, in the units
of the reading it replaces, that the layer keeps up to date every tick:

  1. carry the belief forward with a small model of how the senses change, learned
     from the senses and the commands that were really sent;
  2. correct it with the reading only as far as the reading deserves (a Kalman filter
     per wire, with the noise of every wire learned from the stream alone);
  3. decide, per port, whether a reading that repeats exactly is a new measurement
     (a value that really stays put), a held copy of an old one (a sensor that
     reports a few times a second), or a blank (a hidden target, a dead sensor). The
     layer learns this from what happens when the port moves again: which of the
     three guesses would have predicted the new reading best. A port that stays
     blank for long while the model says it should have moved is dead: the inner
     brain is told it was unplugged, and it is plugged back in when it moves again.

Image and audio ports pass through unchanged; only vector ports get a belief.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..api import Port
from ..layers import Layer
from ..plugs import grown


class Track:
    """Everything the layer keeps about one vector sensor port."""

    def __init__(self, port: Port, sl: slice):
        self.port, self.sl, self.size = port, sl, port.size
        self.plugged = True  # plugged in by the body
        self.dead = False  # judged dead by the layer: hidden from the inner brain
        self.first = True  # the next reading is taken as it is (new or returning port)
        self.snapped = False  # this tick's reading was taken as it is
        self.raw = np.full(port.size, np.nan)  # last reading
        # dynamics model: change of this port's wires = W @ features, by RLS
        self.W = np.zeros((port.size, 0))
        self.P = np.zeros((0, 0))
        self.noise = np.ones(port.size)
        self.acc = np.zeros(0)  # features summed since the last reading that was used
        self.start = np.zeros(port.size)  # belief right after that reading
        self.ticks = 0  # ticks since that reading
        # repeats
        self.run = 0  # ticks the reading has stayed exactly the same
        self.gap = 1.0  # typical length of such a run
        self.onset = None  # (prior x, prior p, posterior x, posterior p) at the last change
        self.shadow: dict[str, list[np.ndarray]] = {}
        self.blank = False  # the current run started with a known blank value
        self.mode = "A"  # "A": repeats are measurements; "B": repeats carry nothing new
        self.err = {"A": 0.0, "skip": 0.0}
        self.runs = 0  # runs whose end has been judged
        self.blanks: deque = deque(maxlen=8)  # values this port went blank with before

    def grow(self, columns: int, p0: float):
        old = self.P.shape[0]
        self.P = grown(self.P, (columns, columns))
        self.P[range(old, columns), range(old, columns)] = p0
        self.W = grown(self.W, (self.size, columns))
        self.acc = grown(self.acc, (columns,))


class Belief(Layer):
    def __init__(
        self,
        seed=0,
        inner="planner",
        lam=0.999,  # forgetting of the dynamics model, per reading used
        p0=10.0,
        rate_scale=0.05,  # how fast the noise levels follow the innovations
        rate_shape=0.1,  # how fast the trust follows the innovation correlation
        dead_after=5.0,  # seconds of blank (and at least 20 typical holds) before a port counts as dead
        skip=True,  # ingredient: repeats may be judged as held copies or blanks
        blanks=True,  # ingredient: remember the values a port goes blank with
        dead=True,  # ingredient: unplug dead ports from the inner brain
        model=True,  # ingredient: carry beliefs forward with the dynamics model
        adapt=True,  # ingredient: learn the noise of every wire (else trust readings fully)
    ):
        super().__init__(seed, inner)
        self.lam, self.p0 = lam, p0
        self.rate_scale, self.rate_shape = rate_scale, rate_shape
        self.dead_after = dead_after
        self.use_skip, self.use_blanks, self.use_dead = skip, blanks, dead
        self.use_model, self.use_adapt = model, adapt
        self.tracks: dict[str, Track] = {}
        self.passthrough: dict[str, Port] = {}  # image and audio ports
        self.motors: dict[str, slice] = {}
        self.motor_ports: dict[str, Port] = {}
        self.active_motors: set[str] = set()
        self.n = 0  # sensor slots
        self.m = 0  # motor slots
        # per wire
        self.x = np.zeros(0)  # belief
        self.d = np.zeros(0)  # its change over the last tick
        self.p = np.zeros(0)  # its variance
        self.logq = np.zeros(0)  # process noise per tick (log)
        self.logR = np.zeros(0)  # reading noise (log)
        self.eps = np.zeros(0)  # last normalised innovation
        self.lo = np.zeros(0)
        self.hi = np.zeros(0)
        self.u = np.zeros(0)  # last command sent
        # features [1, x, d, u], each keeping its column for life
        self.order: list[tuple] = [("1",)]
        self.take = np.zeros(1, dtype=int)
        self.dt = None
        self.log = {"dead": 0.0, "skip": 0.0, "gain": 0.0}

    # ----------------------------------------------------------------- plugs

    def attach(self, port):
        if port.kind == "actuator":
            if port.name not in self.motors:
                self.motors[port.name] = slice(self.m, self.m + port.size)
                self.m += port.size
                self.motor_ports[port.name] = port
                self.u = grown(self.u, (self.m,))
                self._relayout()
            self.active_motors.add(port.name)
        elif port.modality != "vector":
            self.passthrough[port.name] = port
        else:
            tr = self.tracks.get(port.name)
            if tr is None:
                tr = Track(port, slice(self.n, self.n + port.size))
                self.tracks[port.name] = tr
                self.n += port.size
                n = self.n
                self.x, self.d = grown(self.x, (n,)), grown(self.d, (n,))
                self.p = grown(self.p, (n,), 1.0)
                self.logq = grown(self.logq, (n,), np.log(1e-2))
                self.logR = grown(self.logR, (n,), np.log(1e-4))
                self.eps = grown(self.eps, (n,))
                self.lo, self.hi = grown(self.lo, (n,), np.inf), grown(self.hi, (n,), -np.inf)
                self._relayout()
            tr.plugged, tr.dead, tr.first, tr.run = True, False, True, 0
            tr.shadow = {}
        self.inner.attach(port)

    def detach(self, name):
        if name in self.tracks:
            tr = self.tracks[name]
            tr.plugged = False
            if tr.dead:  # already hidden from the inner brain
                tr.dead = False
                return
        self.active_motors.discard(name)
        self.passthrough.pop(name, None)
        self.inner.detach(name)

    def _relayout(self):
        fresh = [("1",)] + [("x", i) for i in range(self.n)] + [("d", i) for i in range(self.n)]
        fresh += [("u", j) for j in range(self.m)]
        known = set(self.order)
        self.order += [f for f in fresh if f not in known]
        position = {f: i for i, f in enumerate(fresh)}
        self.take = np.array([position[f] for f in self.order], dtype=int)
        for tr in self.tracks.values():
            tr.grow(len(self.order), self.p0)

    def _features(self):
        return np.concatenate([[1.0], self.x, self.d, self.u])[self.take]

    def _columns(self, on_x: np.ndarray, on_u: np.ndarray) -> np.ndarray:
        """Columns whose wire is plugged in now."""
        cols = []
        for c, f in enumerate(self.order):
            if f[0] == "1" or (f[0] in "xd" and on_x[f[1]]) or (f[0] == "u" and on_u[f[1]]):
                cols.append(c)
        return np.array(cols, dtype=int)

    # ----------------------------------------------------------------- living

    def step(self, senses, valence, dt):
        on_x = np.zeros(self.n, dtype=bool)
        for tr in self.tracks.values():
            if tr.plugged and tr.port.name in senses:
                on_x[tr.sl] = True
        on_u = np.zeros(self.m, dtype=bool)
        for name in self.active_motors:
            on_u[self.motors[name]] = True
        key = (on_x.tobytes(), on_u.tobytes(), len(self.order))
        if getattr(self, "_colkey", None) != key:
            self._colkey, self._cols = key, self._columns(on_x, on_u)
        cols = self._cols

        phi = self._features()
        x_new, p_new = self.x.copy(), self.p.copy()
        q, R = np.exp(self.logq), np.exp(self.logR)
        skipped = 0
        for tr in self.tracks.values():
            if not on_x[tr.sl].any():
                continue
            sl = tr.sl
            delta = tr.W[:, cols] @ phi[cols] if self.use_model else np.zeros(tr.size)
            tr.acc[cols] += phi[cols]
            tr.ticks += 1
            xp, pp = self.x[sl] + delta, self.p[sl] + q[sl]
            y = np.asarray(senses[tr.port.name], dtype=float)
            x_out, p_out, skip = self._port(tr, y, xp, pp, delta, q[sl], R[sl], cols, dt)
            x_new[sl], p_new[sl] = x_out, p_out
            skipped += skip
        # the belief stays within (a bit more than) the range the readings have shown
        margin = 0.25 * np.maximum(self.hi - self.lo, 0.0) + 1e-6
        ok = np.isfinite(self.lo)
        x_new[ok] = np.clip(x_new[ok], self.lo[ok] - margin[ok], self.hi[ok] + margin[ok])
        self.d = np.where(on_x, x_new - self.x, 0.0)
        for tr in self.tracks.values():
            if tr.snapped:
                self.d[tr.sl] = 0.0
                tr.snapped = False
        self.x, self.p = x_new, p_new
        self.log["skip"] += 0.01 * (skipped - self.log["skip"])

        inner_senses = {}
        for name, value in senses.items():
            tr = self.tracks.get(name)
            if tr is None:
                inner_senses[name] = value
            elif not tr.dead:
                inner_senses[name] = self.x[tr.sl].copy()
        commands = self.inner.step(inner_senses, valence, dt)

        u = np.zeros(self.m)
        if isinstance(commands, dict):
            for name in self.active_motors:
                c = commands.get(name)
                if c is not None and np.shape(c) == (self.motor_ports[name].size,) and np.all(np.isfinite(c)):
                    u[self.motors[name]] = np.clip(c, -1, 1)
        self.u = u
        return commands

    def _port(self, tr: Track, y, xp, pp, delta, q, R, cols, dt):
        """One port, one tick: returns the new belief, its variance, and 1 if the reading was not used."""
        tr.snapped = False
        changed = tr.first or not np.array_equal(y, tr.raw)
        held, tr.raw = tr.raw, y.copy()
        if tr.first:
            tr.first = False
            tr.run, tr.shadow, tr.blank = 0, {}, False
            tr.acc[:] = 0.0
            tr.start, tr.ticks = y.copy(), 0
            tr.onset = (y.copy(), R.copy(), y.copy(), R.copy())
            tr.snapped = True
            if tr.dead:
                tr.dead = False
                self.inner.attach(tr.port)
            self._range(tr, y)
            return y.copy(), R.copy(), 0

        if changed:
            if tr.dead:  # it moves again: plug it back in, and take the reading as it is
                tr.dead = False
                self.inner.attach(tr.port)
                tr.first = True
                return self._port(tr, y, xp, pp, delta, q, R, cols, dt)
            if tr.run > 0:
                self._judge(tr, y, held, delta)
            tr.run, tr.shadow = 0, {}
            S = pp + R
            k = pp / S if self.use_adapt else np.ones_like(pp)
            e = y - xp
            post_x, post_p = xp + k * e, (1 - k) * pp
            tr.onset = (xp, pp, post_x, post_p)
            tr.blank = self.use_skip and self.use_blanks and tr.mode == "B" and y.tobytes() in tr.blanks
            if tr.blank:
                return xp, pp, 1
            self._learn(tr, y, e, S, pp, R, cols)
            self._range(tr, y)
            self.log["gain"] += 0.001 * (float(np.mean(k)) - self.log["gain"])
            return post_x, post_p, 0

        # the reading repeats exactly
        tr.run += 1
        if not tr.shadow:
            xp0, pp0, xs, ps = tr.onset
            tr.shadow = {"A": [xs.copy(), ps.copy()], "B": [xs.copy(), ps.copy()], "C": [xp0.copy(), pp0.copy()]}
        for h, (xh, ph) in tr.shadow.items():
            xh += delta
            ph += q
        xa, pa = tr.shadow["A"]  # as a measurement
        ka = pa / (pa + R) if self.use_adapt else np.ones_like(pa)
        xa += ka * (y - xa)
        pa *= 1 - ka

        if self.use_dead and not tr.dead and tr.run > max(self.dead_after / dt, 20 * tr.gap):
            # blank for long: dead if the port carries nothing new, or if the model says it should have moved
            xc, pc = tr.shadow["C"]
            far = float(np.mean((xc - y) ** 2 / (pc + R))) > 9.0
            if tr.mode == "B" or far:
                tr.dead = True
                self.inner.detach(tr.port.name)
                self.log["dead"] += 1
        if not self.use_skip or tr.mode == "A":
            return xa.copy(), pa.copy(), 0
        h = "C" if tr.blank else "B"
        return tr.shadow[h][0].copy(), tr.shadow[h][1].copy(), 1

    def _judge(self, tr: Track, y, held, delta):
        """A run of repeats has ended: which guess about it would have predicted the new reading?"""
        err = {h: float(np.sum((y - (xh + delta)) ** 2)) for h, (xh, ph) in tr.shadow.items()}
        skip = min(err["B"], err["C"])
        if tr.runs == 0:
            tr.err = {"A": err["A"], "skip": skip}
        else:
            r = 0.1
            tr.err["A"] += r * (err["A"] - tr.err["A"])
            tr.err["skip"] += r * (skip - tr.err["skip"])
        tr.runs += 1
        tr.gap += 0.05 * (tr.run - tr.gap)
        ea, es = tr.err["A"], tr.err["skip"]
        if tr.mode == "A" and ((tr.runs >= 1 and es < 0.5 * ea) or (tr.runs >= 5 and es < 0.8 * ea)):
            tr.mode = "B"
        elif tr.mode == "B" and es > ea:
            tr.mode = "A"
        if err["C"] < 0.5 * err["B"]:  # the value the run started with was not a reading: a blank
            value = held.tobytes()
            if value not in tr.blanks:
                tr.blanks.append(value)

    def _learn(self, tr: Track, y, e, S, pp, R, cols):
        """A reading was used: refit the dynamics model on the stretch since the last one, adapt the noise."""
        sl = tr.sl
        f = tr.acc[cols]
        target = y - tr.start
        P = tr.P[np.ix_(cols, cols)]
        Pf = P @ f
        g = Pf / (self.lam + f @ Pf)
        err = target - tr.W[:, cols] @ f
        bound = 4.0 * np.sqrt(tr.noise) + 1e-9
        tr.noise += 0.01 * (np.minimum(err**2, bound**2) - tr.noise)
        tr.W[:, cols] += np.outer(np.clip(err, -bound, bound), g)
        P = (P - np.outer(g, Pf)) / self.lam
        cap = np.sqrt(np.minimum(1.0, self.p0 / np.maximum(np.diag(P), 1e-12)))
        P *= cap[:, None] * cap[None, :]
        tr.P[np.ix_(cols, cols)] = 0.5 * (P + P.T)
        tr.acc[:] = 0.0
        tr.ticks = 0

        if self.use_adapt:
            eps = e / np.sqrt(S)
            nu = np.minimum(eps**2, 9.0)
            corr = np.clip(eps * self.eps[sl], -3.0, 3.0)
            self.eps[sl] = eps
            self.logq[sl] += self.rate_scale * (nu - 1) * pp / S + self.rate_shape * corr
            self.logR[sl] += self.rate_scale * (nu - 1) * R / S - self.rate_shape * corr
            self.logR[sl] = np.clip(self.logR[sl], np.log(1e-12), np.log(1e4))
            self.logq[sl] = np.clip(self.logq[sl], self.logR[sl] + np.log(1e-8), self.logR[sl] + np.log(1e6))
        k = pp / S if self.use_adapt else np.ones_like(pp)
        tr.start = (y - e) + k * e  # the belief right after this reading

    def _range(self, tr: Track, y):
        sl = tr.sl
        self.lo[sl] = np.minimum(self.lo[sl], y)
        self.hi[sl] = np.maximum(self.hi[sl], y)

    def stats(self):
        out = dict(self.inner.stats())
        out.update({f"belief_{k}": float(v) for k, v in self.log.items()})
        return out


BRAIN = Belief
