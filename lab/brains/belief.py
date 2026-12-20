"""Belief: a layer that hands the inner brain its own estimate of every sense.

The inner brain does not see the raw readings of the vector sensors. It sees a belief per
wire, in the units of the reading it replaces, kept up to date every tick:

  1. Carry it forward. A small linear model, learned from the stream, says how every wire
     changes from one tick to the next given the beliefs, how they are moving, and the
     commands that were sent (dead reckoning). A wire's model never reads that wire's own
     value, so it cannot learn to "undo" the wire's noise. A second model per wire reads
     nothing of its own port at all; it carries a port that has no news (a hidden target, a
     held or dead sensor) by the other senses and the commands, instead of extending the
     port's last movement. Both learn only from stretches between two readings that came in
     the port's usual rhythm, never across a gap.
  2. Judge the reading. A reading that changed is news. A reading that repeats exactly,
     to the last bit, while other ports keep changing, is probably a held copy (a sensor
     that reports a few times a second), a blank (a hidden target) or a dead sensor. Whether
     repeats on a port really carry nothing is learned: when the port moves again, the layer
     checks which guess about the repeats would have predicted the new reading best. On a
     port whose repeats carry nothing, the values it goes blank with are remembered, so the
     next blank is recognised at once. When every port repeats at once, the body itself
     stands still and the readings are taken as they are.
  3. Correct it as far as the reading deserves. Per wire, a few fixed-gain filters run side
     by side; the gain that forecasts the next reading best tells how noisy the wire is.
     From it come the noise of the reading and of the model, and a Kalman filter. While no
     reading corrects a wire for longer than its rhythm, the belief grows unsure as fast as
     the model was measured to drift. A precise wire gets gain 1: its belief is exactly its
     reading, and the layer is invisible there.
  4. Fill in from other ports. While a port is missing, the belief of another port that
     reads the same thing stands in for it: a straight-line fit between the two, learned
     while both had news and accepted only if it explains the other port up to that port's
     own noise. A long gap with nothing to fill it makes the shown belief fall back towards
     the wire's usual value, as far as the belief has grown unsure.

Image and audio ports and the commands pass through unchanged.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..api import Port
from ..layers import Layer
from ..plugs import grown

GAINS = np.array([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125])  # the fixed-gain filters run per wire
BETAS = GAINS**2 / (2.0 - GAINS)  # trend gains of the same filters (critically damped)
WARM = 50  # readings a wire must have sent before it may be judged noisy
REACH = 64  # how far ahead the error of carrying a belief with the model alone is measured, in ticks
LIMIT = 5.0  # beliefs enter the model's features clipped to +-5
TINY = 1e-12


def correct(x, p, y, R):
    """A Kalman correction of belief x (variance p) by reading y (noise R); a wire without noise takes y exactly."""
    k = np.where(R == 0, 1.0, p / (p + R + TINY))
    return np.where(R == 0, y, x + k * (y - x)), (1 - k) * p


class Track:
    """Everything the layer keeps about one vector sensor port."""

    def __init__(self, port: Port, sl: slice):
        self.port, self.sl, self.size = port, sl, port.size
        self.plugged = True
        self.first = True  # the next reading is taken as it is (a new or returning port)
        self.news = False  # this tick's reading was news
        self.used = False  # this tick's reading was used (news, or a repeat that counts)
        self.steady = False  # used this tick and the tick before
        self.raw = np.zeros(port.size)  # last reading
        # repeats
        self.run = 0  # ticks the reading has stayed exactly the same
        self.blank_run = False  # the current run started with a remembered blank value
        self.denied = False  # the current run is contradicted by a port that reads the same thing
        self.onset = None  # (own prior x, own prior p, innovation) of the last news
        self.shadow: dict[str, list[np.ndarray]] = {}  # guesses about the current run
        self.verdict = 0.0  # running mean of log(stale error / measured error); < 0: repeats carry nothing
        self.stale_mode = False  # repeats count as readings until a run of them has shown otherwise
        self.runs = 0
        self.blanks: deque = deque(maxlen=8)
        # dynamics model, one recursive least squares per wire; wire i never reads its own value.
        # Rows size..2*size are the gap model: it reads nothing of its own port (neither value nor
        # movement), so it carries a port that has no news by the other senses and the commands.
        self.W = np.zeros((2 * port.size, 0))
        self.P = np.zeros((2 * port.size, 0, 0))
        self.err = np.ones(2 * port.size)
        self.acc = np.zeros(0)  # features summed since the last news
        self.ticks = 0
        self.anchor = np.zeros(port.size)  # own belief right after the last news
        self.interval = 1.0  # mean ticks between news
        self.intervals = 0
        self.selfcol = np.zeros(port.size, dtype=int)  # column of each wire's own value
        self.portcols = np.zeros(0, dtype=int)  # columns of the value and movement of every wire of this port
        # fixed-gain filters, one row per wire
        self.gs = np.zeros((port.size, len(GAINS)))  # level of each filter
        # a second bank that also follows a trend: only its trend is used, as the wire's movement
        self.ga = np.zeros((port.size, len(GAINS)))  # level
        self.gt = np.zeros((port.size, len(GAINS)))  # trend, per tick
        self.tscore = np.zeros((port.size, len(GAINS)))
        self.trend = np.zeros(port.size)  # trend of the best of them
        self.score = np.zeros((port.size, len(GAINS)))
        self.scored = 0
        self.gain = np.ones(port.size)
        # usual value of every wire (for the fall-back of a long gap)
        self.mean = np.zeros(port.size)
        self.var = np.ones(port.size)
        self.seen = 0
        self.filled = -(10**9)  # tick of the last fill-in from another port
        # how far the model alone drifts from the belief: a ghost carried forward without readings
        self.ghost = np.zeros(port.size)
        self.age = 0
        self.drift = np.zeros((port.size, REACH + 1))  # mean squared drift after 0..REACH ticks
        self.links: dict[str, Link] = {}  # fits of this port's reading from other ports' readings

    def grow(self, columns: int, p0: float):
        old = self.P.shape[1]
        P = np.zeros((2 * self.size, columns, columns))
        P[:, :old, :old] = self.P
        P[:, range(old, columns), range(old, columns)] = p0
        self.P = P
        self.W = grown(self.W, (2 * self.size, columns))
        self.acc = grown(self.acc, (columns,))


class Link:
    """A straight-line fit of one port's reading from another's: y_q = W @ [1, y_t], with its residual variance."""

    def __init__(self, nq, nt, p0):
        self.W = np.zeros((nq, nt + 1))
        self.P = np.eye(nt + 1) * p0
        self.S = np.ones(nq)
        self.count = 0

    def learn(self, yt, yq, lam):
        f = np.concatenate([[1.0], yt])
        e = yq - self.W @ f
        self.count += 1
        a = max(0.01, 1.0 / self.count)
        self.S += a * (e**2 - self.S)
        Pf = self.P @ f
        g = Pf / (lam + f @ Pf)
        self.W += np.outer(e, g)
        self.P = (self.P - np.outer(g, Pf)) / lam

    def usable(self, R, var):
        """Rows of q that t explains up to q's own reading noise, with a slope whose sign is sure (two spreads off zero)."""
        exact = self.S < 1.5 * R + 0.02 * var
        slope = np.sum(self.W[:, 1:] ** 2, axis=1)
        unsure = self.S * np.trace(self.P[1:, 1:])  # summed variance of the slope's entries, per row
        return exact & (unsure < 0.25 * slope) & (self.count > 200)


class Belief(Layer):
    def __init__(
        self,
        seed=0,
        inner="planner",
        lam=0.999,  # forgetting of the dynamics model, per example
        p0=10.0,
        rate=0.003,  # how fast the gain scores follow the forecasts
        prefer=0.9,  # a smaller gain must forecast this much better than gain 1 to be used
        doubt=9.0,  # a reading this many variances off that then freezes makes the belief unsure
        model=True,  # ingredient: carry beliefs forward with the dynamics model
        stale=True,  # ingredient: repeats may be judged as carrying nothing
        blanks=True,  # ingredient: remember the values a port goes blank with
        noise=True,  # ingredient: learn the noise of every wire (else every reading is taken as it is)
        fill=True,  # ingredient: fill in a port without news from other ports
        fallback=True,  # ingredient: an unsure belief is shown pulled towards the wire's usual value
        trend=True,  # ingredient: the wire's movement, a feature of the model, comes from filters that follow a trend
        gap=True,  # ingredient: a port without news is carried by a model that reads nothing of that port
    ):
        super().__init__(seed, inner)
        self.lam, self.p0, self.rate, self.prefer, self.doubt = lam, p0, rate, prefer, doubt
        self.use_model, self.use_stale, self.use_blanks = model, stale, blanks
        self.use_noise, self.use_fill, self.use_fallback, self.use_trend = noise, fill, fallback, trend
        self.use_gap = gap
        self.tracks: dict[str, Track] = {}
        self.motors: dict[str, slice] = {}
        self.motor_ports: dict[str, Port] = {}
        self.active_motors: set[str] = set()
        self.n = 0  # sensor wires
        self.m = 0  # motor wires
        self.x = np.zeros(0)  # belief, filled in from other ports where a port has no news
        self.p = np.zeros(0)  # its variance
        self.xo = np.zeros(0)  # own belief: corrected by the port's own readings only
        self.po = np.zeros(0)
        self.R = np.zeros(0)  # reading noise per wire
        self.q = np.zeros(0)  # model noise per wire and tick
        self.d = np.zeros(0)  # how the belief moved over the last tick, corrections left out
        self.delta = np.zeros(0)  # the model's change of this tick
        self.lo = np.zeros(0)
        self.hi = np.zeros(0)
        self.u = np.zeros(0)  # last command sent
        self.shown = np.zeros(0)  # what the inner brain got
        self.order: list[tuple] = [("1",)]  # features [1, x, d, u], each keeping its column for life
        self.column: dict[tuple, int] = {("1",): 0}
        self.take = np.zeros(1, dtype=int)
        self._key = None
        self.tick = 0
        self.pictures: dict[str, np.ndarray] = {}  # last value of every image and audio port
        self.log = {"stale": 0.0, "gain": 1.0, "fill": 0.0}

    # ----------------------------------------------------------------- plugs

    def attach(self, port):
        if port.kind == "actuator":
            if port.name not in self.motors:
                self.motors[port.name] = slice(self.m, self.m + port.size)
                self.motor_ports[port.name] = port
                self.m += port.size
                self.u = grown(self.u, (self.m,))
                self._relayout()
            self.active_motors.add(port.name)
        elif port.modality == "vector":
            tr = self.tracks.get(port.name)
            if tr is None:
                tr = Track(port, slice(self.n, self.n + port.size))
                self.tracks[port.name] = tr
                self.n += port.size
                n = self.n
                for name in ("x", "xo", "R", "q", "d", "delta", "shown"):
                    setattr(self, name, grown(getattr(self, name), (n,)))
                self.p, self.po = grown(self.p, (n,), 1.0), grown(self.po, (n,), 1.0)
                self.lo, self.hi = grown(self.lo, (n,), np.inf), grown(self.hi, (n,), -np.inf)
                self._relayout()
            tr.plugged, tr.first, tr.run, tr.shadow = True, True, 0, {}
        self.inner.attach(port)

    def detach(self, name):
        if name in self.tracks:
            self.tracks[name].plugged = False
        self.active_motors.discard(name)
        self.pictures.pop(name, None)
        self.inner.detach(name)

    def _relayout(self):
        fresh = [("1",)] + [("x", i) for i in range(self.n)] + [("d", i) for i in range(self.n)]
        fresh += [("u", j) for j in range(self.m)]
        known = set(self.order)
        self.order += [f for f in fresh if f not in known]
        self.column = {f: c for c, f in enumerate(self.order)}
        position = {f: i for i, f in enumerate(fresh)}
        self.take = np.array([position[f] for f in self.order], dtype=int)
        for tr in self.tracks.values():
            tr.grow(len(self.order), self.p0)
            tr.selfcol = np.array([self.column[("x", i)] for i in range(tr.sl.start, tr.sl.stop)], dtype=int)
            tr.portcols = np.array([self.column[(k, i)] for k in "xd" for i in range(tr.sl.start, tr.sl.stop)], dtype=int)
        self._key = None

    def _columns(self, on_x, on_u):
        key = (on_x.tobytes(), on_u.tobytes(), len(self.order))
        if key != self._key:
            self._key = key
            on = {"x": on_x, "d": on_x, "u": on_u}
            use = [c for c, f in enumerate(self.order) if f[0] == "1" or on[f[0]][f[1]]]
            self._cols = np.array(use, dtype=int)
        return self._cols

    # ----------------------------------------------------------------- living

    def step(self, senses, valence, dt):
        self.tick += 1
        on_x = np.zeros(self.n, dtype=bool)
        level = np.zeros(self.n)  # the level of a port without news for longer than its rhythm reads as zero
        present = [tr for tr in self.tracks.values() if tr.plugged and tr.port.name in senses]
        for tr in present:
            on_x[tr.sl] = True
            level[tr.sl] = 0.0 if self._missing(tr) else 1.0
        on_u = np.zeros(self.m, dtype=bool)
        for name in self.active_motors:
            on_u[self.motors[name]] = True
        cols = self._columns(on_x, on_u)
        phi = np.concatenate([[1.0], level * np.clip(self.x, -LIMIT, LIMIT), np.clip(self.d, -LIMIT, LIMIT), self.u])[self.take]
        before = self.x.copy()

        readings = {}
        for tr in present:
            y = np.asarray(senses[tr.port.name], dtype=float)
            readings[tr.port.name] = (y, tr.first or not np.array_equal(y, tr.raw))
        moving = {name for name, (y, changed) in readings.items() if changed and not self.tracks[name].first}
        for name, value in senses.items():  # pictures and sound that change also show that the body moves
            if name not in self.tracks:
                if name in self.pictures and not np.array_equal(value, self.pictures[name]):
                    moving.add(name)
                self.pictures[name] = np.array(value, copy=True)

        stale = 0
        for tr in present:
            y, changed = readings[tr.port.name]
            stale += self._own(tr, y, changed, bool(moving - {tr.port.name}), phi, cols)
        if self.use_fill:
            self._fill(present, readings)
        ok = np.isfinite(self.lo)
        margin = 0.25 * np.maximum(self.hi - self.lo, 0.0) + 1e-6
        for v in (self.x, self.xo):  # a belief stays within a little more than the range the readings have shown
            v[ok] = np.clip(v[ok], self.lo[ok] - margin[ok], self.hi[ok] + margin[ok])
        self.log["stale"] += 0.001 * (stale / max(len(present), 1) - self.log["stale"])
        # the belief's own movement: a reading that follows a reading gives the real change; after a
        # gap, a correction or a fill-in, only the model's change counts (a correction is not motion)
        self.d = self.delta.copy()
        for tr in present:
            if tr.steady:
                self.d[tr.sl] = tr.trend if self.use_trend else self.x[tr.sl] - before[tr.sl]

        self.shown = self.x.copy()
        if self.use_fallback:
            for tr in present:
                if not tr.used and tr.seen > 100 and self.tick - tr.filled > 50:
                    sl = tr.sl
                    k = self.p[sl] / (self.p[sl] + tr.var + TINY)
                    self.shown[sl] += k * (tr.mean - self.shown[sl])
        inner_senses = {}
        for name, value in senses.items():
            tr = self.tracks.get(name)
            inner_senses[name] = value if tr is None else self.shown[tr.sl].copy()
        commands = self.inner.step(inner_senses, valence, dt)

        u = np.zeros(self.m)
        if isinstance(commands, dict):
            for name in self.active_motors:
                c = commands.get(name)
                if c is not None and np.shape(c) == (self.motor_ports[name].size,) and np.all(np.isfinite(c)):
                    u[self.motors[name]] = np.clip(c, -1, 1)
        self.u = u
        return commands

    def _own(self, tr: Track, y, changed, others_move, phi, cols) -> int:
        """Carry one port forward and correct it with its own reading. Returns 1 if the reading was not used."""
        sl = tr.sl
        was = tr.used
        tr.news = tr.used = False
        if self.use_model:
            both = tr.W[:, cols] @ phi[cols]
            delta = both[tr.size :] if (self.use_gap and not changed) else both[: tr.size]  # no news: the gap model
        else:
            delta = np.zeros(tr.size)
        delta = np.clip(np.nan_to_num(delta), -LIMIT, LIMIT)  # a model gone wrong cannot throw the belief far
        self.delta[sl] = delta
        tr.acc[cols] += phi[cols]
        tr.ticks += 1
        tr.ghost += delta
        tr.age += 1
        q, R = self.q[sl], self.R[sl]
        grow = q
        if tr.ticks > 2 * tr.interval + 1:  # a gap longer than this port's rhythm: doubt grows as measured
            t = min(tr.ticks, REACH)
            step = tr.drift[:, t] - tr.drift[:, t - 1] if tr.ticks <= REACH else tr.drift[:, REACH] / REACH
            grow = np.maximum(q, step)
        span = np.where(np.isfinite(self.lo[sl]), self.hi[sl] - self.lo[sl], 0.0)
        cap = np.maximum(4.0 * tr.var, 0.25 * span**2) + R  # nothing corrects it: at most as unsure as the range seen
        xp, pp = self.x[sl] + delta, np.minimum(self.p[sl] + grow, np.maximum(cap, self.p[sl]))
        op, opp = self.xo[sl] + delta, np.minimum(self.po[sl] + grow, np.maximum(cap, self.po[sl]))

        if tr.first:  # a new or returning port: take the reading as it is
            tr.first, tr.raw, tr.run, tr.shadow, tr.blank_run, tr.denied = False, y.copy(), 0, {}, False, False
            self.x[sl], self.xo[sl], self.p[sl], self.po[sl] = y, y, R, R
            tr.anchor, tr.acc[:], tr.ticks = y.copy(), 0.0, 0
            tr.gs[:], tr.ga[:], tr.gt[:], tr.trend[:] = y[:, None], y[:, None], 0.0, 0.0
            tr.onset = (y.copy(), R.copy(), np.zeros(tr.size))
            tr.news, tr.used, tr.steady = True, True, False
            tr.ghost, tr.age = y.copy(), 0
            self.delta[sl] = 0.0
            self._usual(tr, y)
            return 0

        if changed:
            held, tr.raw = tr.raw, y.copy()
            if tr.run > 0 and tr.shadow:
                self._judge(tr, y, held, delta)
            tr.run, tr.shadow, tr.denied = 0, {}, False
            tr.blank_run = self.use_stale and self.use_blanks and tr.stale_mode and y.tobytes() in tr.blanks
            if tr.blank_run:  # a value this port goes blank with: no news
                tr.onset = (op.copy(), opp.copy(), np.zeros(tr.size))
                self.x[sl], self.p[sl], self.xo[sl], self.po[sl] = xp, pp, op, opp
                tr.steady = False
                return 1
            e = y - op
            if self.use_model and tr.ticks <= 2 * tr.interval + 1:  # learn from clean stretches only, not across a gap
                self._learn(tr, y, cols)
            else:
                tr.intervals += 1
                tr.interval += max(0.01, 1.0 / tr.intervals) * (tr.ticks - tr.interval)
            if self.use_noise:
                self._learn_gain(tr, y, op)
            R = self.R[sl]
            self.x[sl], self.p[sl] = correct(xp, pp, y, R)
            self.xo[sl], self.po[sl] = correct(op, opp, y, R)
            ko = np.where(R == 0, 1.0, opp / (opp + R + TINY))
            tr.onset = (op.copy(), opp.copy(), e)
            tr.anchor, tr.acc[:], tr.ticks = self.xo[sl].copy(), 0.0, 0
            tr.news, tr.used, tr.steady = True, True, was
            self._usual(tr, y)
            self._measure_drift(tr)
            self.log["gain"] += 0.001 * (float(np.mean(ko)) - self.log["gain"])
            return 0

        # the reading repeats exactly
        tr.run += 1
        if not tr.shadow:
            xo0, po0, _ = tr.onset
            post = [self.xo[sl].copy(), self.po[sl].copy()]  # own belief right after the onset
            tr.shadow = {"A": [v.copy() for v in post], "B": [v.copy() for v in post], "C": [xo0.copy(), po0.copy()]}
        lo, hi = self.lo[sl], self.hi[sl]
        margin = 0.25 * np.maximum(hi - lo, 0.0) + 1e-6
        for xh, ph in tr.shadow.values():  # each guess moves as the belief does, within the range seen
            xh += delta
            ph += q
            np.clip(xh, lo - margin, hi + margin, out=xh)
        xa, pa = tr.shadow["A"]  # the repeats as measurements
        xa[:], pa[:] = correct(xa, pa, y, R)

        if self.use_stale and self.use_fill and not tr.denied and tr.run > 2 * tr.interval + 1 and self._denied(tr, y):
            tr.denied = True  # a dead sensor: another port that reads the same thing says otherwise
            pp, opp = np.maximum(pp, cap), np.maximum(opp, cap)
        held = bool(np.any(R > 0))  # a noisy wire cannot repeat to the last bit: this is a held copy
        if not (self.use_stale and others_move and (held or tr.stale_mode or tr.blank_run or tr.denied)):
            self.x[sl], self.p[sl] = correct(xp, pp, y, R)
            self.xo[sl], self.po[sl] = xa.copy(), pa.copy()
            tr.used, tr.steady = True, was
            return 0
        # no news: carry on with the model alone
        if tr.run == 1 and not tr.blank_run:
            _, po0, e0 = tr.onset
            odd = e0**2 > self.doubt * (po0 + R + TINY)  # a surprising reading that then froze is doubtful
            pp, opp = np.where(odd, np.maximum(pp, e0**2), pp), np.where(odd, np.maximum(opp, e0**2), opp)
        self.x[sl], self.p[sl], self.xo[sl], self.po[sl] = xp, pp, op, opp
        tr.steady = False
        return 1

    def _measure_drift(self, tr: Track):
        """News: how far has the ghost drifted from the own belief? Restart it now and then."""
        if 0 < tr.age <= REACH:
            e2 = (tr.ghost - self.xo[tr.sl]) ** 2
            tr.drift[:, tr.age] += 0.02 * (e2 - tr.drift[:, tr.age])
            np.maximum.accumulate(tr.drift, axis=1, out=tr.drift)
        if tr.age >= REACH // 2 + (self.tick % (REACH // 2)) or tr.age > REACH:
            tr.ghost, tr.age = self.xo[tr.sl].copy(), 0

    def _judge(self, tr: Track, y, held, delta):
        """A run of repeats has ended: which guess about it would have predicted the new reading?"""
        err = {h: float(np.sum((y - (xh + delta)) ** 2)) for h, (xh, ph) in tr.shadow.items()}
        skip = min(err["B"], err["C"])
        scale = float(np.sum(self.R[tr.sl] + self.q[tr.sl])) + 1e-9
        verdict = np.log((skip + scale) / (err["A"] + scale))
        tr.verdict += (0.2 if tr.runs else 1.0) * (verdict - tr.verdict)
        tr.runs += 1
        if tr.stale_mode and tr.verdict > np.log(1.5):
            tr.stale_mode = False
        elif not tr.stale_mode and tr.verdict < -np.log(1.5):
            tr.stale_mode = True
        if tr.stale_mode and not tr.blank_run and err["C"] < 0.5 * err["B"]:  # the value the run started with was not a reading
            value = held.tobytes()
            if value not in tr.blanks:
                tr.blanks.append(value)

    def _learn(self, tr: Track, y, cols):
        """News on this port: refit the dynamics model on the stretch since the last news."""
        n = tr.size
        F = np.repeat(tr.acc[cols][None, :], 2 * n, axis=0)
        own = np.searchsorted(cols, tr.selfcol)
        F[np.arange(n), own] = 0.0  # a wire's model never reads the wire itself
        mine = np.isin(cols, tr.portcols)
        F[n:, mine] = 0.0  # the gap model reads nothing of its own port
        P = tr.P[:, cols[:, None], cols[None, :]]
        Pf = np.einsum("ijk,ik->ij", P, F)
        g = Pf / (self.lam + np.einsum("ij,ij->i", F, Pf))[:, None]
        e = np.tile(y - tr.anchor, 2) - np.einsum("ij,ij->i", tr.W[:, cols], F)
        bound = 4.0 * np.sqrt(tr.err) + 1e-9
        tr.err += 0.01 * (np.minimum(e**2, bound**2) - tr.err)
        tr.W[:, cols] += np.clip(e, -bound, bound)[:, None] * g
        P = (P - g[:, :, None] * Pf[:, None, :]) / self.lam
        diag = np.einsum("ijj->ij", P)
        cap = np.sqrt(np.minimum(1.0, self.p0 / np.maximum(diag, TINY)))
        P *= cap[:, :, None] * cap[:, None, :]
        tr.P[:, cols[:, None], cols[None, :]] = 0.5 * (P + P.transpose(0, 2, 1))
        tr.intervals += 1
        tr.interval += max(0.01, 1.0 / tr.intervals) * (tr.ticks - tr.interval)

    def _learn_gain(self, tr: Track, y, op):
        """Score the fixed-gain filters on this reading; set the noise of reading and model from the best."""
        sl = tr.sl
        prior = tr.gs + (op - tr.anchor)[:, None]  # each filter moved as far as the model moved the own belief
        e = y[:, None] - prior
        tr.scored += 1
        r = max(self.rate, 1.0 / tr.scored)
        cap = 16 * tr.score + 1e-9 if tr.scored > 10 else np.inf
        tr.score += r * (np.minimum(e**2, cap) - tr.score)
        tr.gs = prior + GAINS[None, :] * e
        best = np.argmin(tr.score, axis=1)
        rows = np.arange(tr.size)
        use = np.where(tr.score[rows, best] < self.prefer * tr.score[:, 0], best, 0)
        if tr.scored < WARM:  # too few readings to call a wire noisy: take them as they are
            use[:] = 0
        g, s = GAINS[use], tr.score[rows, use]
        tr.gain = g
        self.R[sl] = (1 - g) * s
        self.q[sl] = g**2 * s / max(tr.interval, 1.0)
        if self.use_trend:  # filters that carry their level forward with their own trend
            gap = max(tr.ticks, 1)
            prior = tr.ga + gap * tr.gt
            e = y[:, None] - prior
            cap = 16 * tr.tscore + 1e-9 if tr.scored > 10 else np.inf
            tr.tscore += r * (np.minimum(e**2, cap) - tr.tscore)
            tr.ga = prior + GAINS[None, :] * e
            tr.gt += BETAS[None, :] * e / gap
            best = np.argmin(tr.tscore, axis=1)
            use = np.where(tr.tscore[rows, best] < self.prefer * tr.tscore[:, 0], best, 0)
            tr.trend = tr.gt[rows, use]

    def _denied(self, tr: Track, y) -> bool:
        """Does a port that reads the same thing as this one contradict its repeated reading?"""
        for q in self.tracks.values():
            link = q.links.get(tr.port.name)
            if q is tr or link is None or not q.plugged or self._missing(q) or q.seen < 2:
                continue
            rows = link.usable(self.R[q.sl], q.var)
            if not rows.any():
                continue
            B, c = link.W[rows, 1:], link.W[rows, 0]
            V = self.po[q.sl][rows] + np.maximum(link.S[rows] - self.R[q.sl][rows], 0.0) + 0.02 * q.var[rows]
            nu = self.xo[q.sl][rows] - c - B @ y
            if np.mean(nu**2 / (V + TINY)) > 9.0:
                return True
        return False

    def _missing(self, tr: Track) -> bool:
        """No news on this port for longer than its usual rhythm (hidden, held too long or dead)."""
        return not tr.used and tr.ticks > 2 * tr.interval + 1

    def _fill(self, present, readings):
        """A port that is missing gets its belief from the belief of a port that reads the same thing.

        Links are learned from readings while both ports have news. Port q reads what port t
        reads if q's reading is explained by t's reading (a straight-line fit q = B t + c) up to
        q's own reading noise; a relation that a controller creates between a wire it steers and
        one it watches is never that exact, so it is not used. While t is missing, q's own
        belief (already averaged over its readings) is a measurement of t, with the spread of
        q's belief plus whatever the fit leaves unexplained beyond q's reading noise. It corrects
        t's own belief in a Kalman step, fresh every tick, so the stand-in never feeds back into
        t's own belief.
        """
        for tr in present:
            if tr.news:
                yt = readings[tr.port.name][0]
                for q in present:
                    if q is not tr and q.news and (self.tick % 3 == 0 or q.interval > 1.5 or tr.interval > 1.5):
                        link = q.links.get(tr.port.name)
                        if link is None:
                            link = q.links[tr.port.name] = Link(q.size, tr.size, self.p0)
                        link.learn(yt, readings[q.port.name][0], 1.0 - 0.05 * (1.0 - self.lam))
        filled = 0
        for tr in present:
            if not self._missing(tr):
                continue
            sl = tr.sl
            x, p = self.xo[sl].copy(), self.po[sl].copy()
            done = False
            for q in present:
                link = q.links.get(tr.port.name)
                if q is tr or link is None or self._missing(q) or q.seen < 2:
                    continue
                rows = link.usable(self.R[q.sl], q.var)
                if not rows.any():
                    continue
                B, c = link.W[rows, 1:], link.W[rows, 0]
                V = self.po[q.sl][rows] + np.maximum(link.S[rows] - self.R[q.sl][rows], 0.0) + 0.02 * q.var[rows]
                PB = p[:, None] * B.T
                K = np.linalg.solve(B @ PB + np.diag(V + TINY), PB.T).T
                x = x + K @ (self.xo[q.sl][rows] - c - B @ x)
                p = np.maximum(p - np.einsum("ij,ji->i", K, B) * p, 0.0)
                done = True
            if done:
                self.x[sl], self.p[sl] = x, p
                tr.filled = self.tick
                filled += 1
        self.log["fill"] += 0.001 * (filled / max(len(present), 1) - self.log["fill"])

    def _usual(self, tr: Track, y):
        sl = tr.sl
        self.lo[sl] = np.minimum(self.lo[sl], y)
        self.hi[sl] = np.maximum(self.hi[sl], y)
        tr.seen += 1
        a = max(0.001, 1.0 / tr.seen)
        tr.mean += a * (y - tr.mean)
        tr.var += a * ((y - tr.mean) ** 2 - tr.var)

    def stats(self):
        out = dict(self.inner.stats())
        out.update({f"belief_{k}": float(v) for k, v in self.log.items()})
        return out


BRAIN = Belief
