"""Planner: learn a model of the body while living in it, and plan with that model.

Every tick the brain does two things.

Learn. Small models are refitted online, every tick, by recursive least squares:
  - a forward model: how will my senses change next tick, given what I sense now, how
    that was changing, and what I send to the motors;
  - a valence model: how good will the next moment feel;
  - (optional) a value: how good is it to be here, counting the time after a plan ends.

Plan. Imagine many short command sequences, roll each one out in the forward model,
add up the valence it predicts, and send the first command of the best ones. Small
random probes ride on every command so the model keeps seeing what each motor does; a
motor the model knows little about gets big probes (babbling).
"""

from __future__ import annotations

import numpy as np

from ..api import Brain
from ..plugs import Plugboard, grown

LIMIT = 5.0  # imagined senses are clipped to +-5, so a bad model cannot run away
KNOTS = (-0.5, 0.0, 0.5)  # where the valence basis may bend


# --------------------------------------------------------------------------- features
#
# Every model here is linear in a list of features. Each feature has a name such as
# ("z", 3) (sense 3) or ("zu", 3, 1) (sense 3 times command 1) and keeps its column for
# life: when a port is plugged in, new features are appended and nothing learned moves.
# A "channel" is one number of one port: ("z", i) for a sense, ("u", j) for a command.


class Granules:
    """A fixed random nonlinear expansion, like the granule cells of the cerebellum.

    Each unit reads `fan` channels through fixed random weights and squashes the sum
    into [-1, 1]. The forward model reads them out linearly, which lets it learn effects
    that depend on the state in curved ways (a pole that has fallen no longer moves,
    the hand moves differently depending on how the elbow is bent).

    Every channel gets `per_channel` units of its own when it first appears (fewer
    when many channels arrive at once), with partners drawn from the channels plugged
    in at that moment. Existing units never change, so a new device adds knowledge
    without disturbing the old.
    """

    def __init__(self, rng, per_channel: int, budget: int = 200, fan: int = 4, gain: float = 0.75):
        self.rng, self.per_channel, self.budget, self.fan, self.gain = rng, per_channel, budget, fan, gain
        self.inputs: list[tuple] = []  # the channels each unit reads
        self.w = np.zeros((0, fan))
        self.b = np.zeros(0)
        self.covered: set = set()
        self.matrix = np.zeros((0, 0))

    def grow(self, channels: list[tuple]) -> None:
        new = [c for c in channels if c not in self.covered]
        # Channels that arrive together share a budget, so a 48-pixel eye does not
        # cost a thousand units (the planner has to stay fast enough to live).
        count = max(1, min(self.per_channel, self.budget // max(len(new), 1)))
        for c in new:
            others = [o for o in channels if o != c]
            for _ in range(count):
                k = min(self.fan - 1, len(others))
                pick = [others[i] for i in self.rng.choice(len(others), k, replace=False)] if k else []
                ins = [c, *pick]
                self.inputs.append(tuple(ins + [c] * (self.fan - len(ins))))
            self.w = np.vstack([self.w, self.gain * self.rng.standard_normal((count, self.fan))])
            self.b = np.concatenate([self.b, self.rng.uniform(-1, 1, count)])
            self.covered.add(c)

    def locate(self, nz: int, nu: int) -> None:
        """Lay the sparse wiring out as one matrix from [senses, commands] to units."""
        pos = np.array([[i if kind == "z" else nz + i for kind, i in ins] for ins in self.inputs], dtype=int)
        self.matrix = np.zeros((nz + nu, len(self.inputs)))
        if len(self.inputs):
            np.add.at(self.matrix, (pos, np.arange(len(self.inputs))[:, None]), self.w)

    def __call__(self, z, u):
        # A hard tanh: the same saturating shape, twenty times cheaper than np.tanh.
        return np.clip(np.concatenate([z, u], axis=-1) @ self.matrix + self.b, -1.0, 1.0)


def forward_names(nz, nu, ng):
    """Bias, senses, their last change, commands, every sense times every command, granules.

    The products let a motor's effect depend on the state (a thruster pushes along
    where the drone is tilted, a turn shifts what the eye sees).
    """
    return (
        [("1",)]
        + [("z", i) for i in range(nz)]
        + [("d", i) for i in range(nz)]
        + [("u", j) for j in range(nu)]
        + [("zu", i, j) for i in range(nz) for j in range(nu)]
        + [("g", k) for k in range(ng)]
    )


def forward_values(z, d, u, g):
    zu = (z[..., :, None] * u[..., None, :]).reshape(*z.shape[:-1], -1)
    return np.concatenate([np.ones((*z.shape[:-1], 1)), z, d, u, zu, g], axis=-1)


def valence_names(nz, nu, ng):
    """Bias, senses, and |sense - c| at a few knots c.

    Valence is learned as a piecewise-linear function of each sense: it can make a cone
    ("good near the target", which levels off far away) as well as a bowl ("keep the
    pole near upright"). Squares alone were weak in the near-target worlds, |z| alone failed
    the cartpole; see research/branches/1-planner.md.
    """
    return [("1",)] + [("z", i) for i in range(nz)] + [(f"h{k}", i) for k in range(len(KNOTS)) for i in range(nz)]


def valence_values(z):
    return np.concatenate([np.ones((*z.shape[:-1], 1)), z, *[np.abs(z - c) for c in KNOTS]], axis=-1)


class Layout:
    """Keeps every feature in the column it got when it first appeared."""

    def __init__(self, names, granules):
        self.names_for, self.granules = names, granules
        self.order: list[tuple] = []  # names in order of appearance: column = position
        self.take = np.zeros(0, dtype=int)  # column -> position in the freshly computed vector
        self._cache = (None, None)

    def resize(self, nz, nu, ng):
        fresh = self.names_for(nz, nu, ng)
        known = set(self.order)
        self.order += [name for name in fresh if name not in known]
        position = {name: i for i, name in enumerate(fresh)}
        self.take = np.array([position[name] for name in self.order], dtype=int)
        self._cache = (None, None)

    def channels(self, name):
        """The channels a feature depends on."""
        kind, *idx = name
        if kind == "1":
            return []
        if kind == "u":
            return [("u", idx[0])]
        if kind == "zu":
            return [("z", idx[0]), ("u", idx[1])]
        if kind == "g":
            return list(self.granules.inputs[idx[0]])
        return [("z", idx[0])]

    def active(self, on: set) -> np.ndarray:
        """Columns of the features whose channels are all plugged in right now."""
        key = frozenset(on)
        if self._cache[0] != key:
            cols = [c for c, name in enumerate(self.order) if all(ch in on for ch in self.channels(name))]
            self._cache = (key, np.array(cols, dtype=int))
        return self._cache[1]

    def __len__(self):
        return len(self.order)


# --------------------------------------------------------------------------- learning


class RLS:
    """Recursive least squares with forgetting: y = W f, refitted after every example.

    `P` measures how unsure the brain still is about each weight. Forgetting (`lam` < 1)
    lets old examples fade so the model can follow a body that changes. Only the
    columns in use are touched, so what was learned about an unplugged device is kept.
    Errors far outside the usual range are clipped: a pole that is put back upright, or
    a target that jumps, should not wreck the model.
    """

    def __init__(self, lam: float, p0: float):
        self.lam, self.p0 = lam, p0
        self.W = np.zeros((0, 0))
        self.P = np.zeros((0, 0))
        self.noise = np.zeros(0)  # running mean squared error per output

    def grow(self, outputs: int, columns: int):
        old = self.P.shape[0]
        self.P = grown(self.P, (columns, columns))
        self.P[range(old, columns), range(old, columns)] = self.p0
        self.W = grown(self.W, (outputs, columns))
        self.noise = grown(self.noise, (outputs,), 1.0)

    def update(self, f, y, cols, outs):
        """Learn from one example; `cols` and `outs` are the columns and outputs in use."""
        P = self.P[np.ix_(cols, cols)]
        f = f[cols]
        Pf = P @ f
        gain = Pf / (self.lam + f @ Pf)
        error = y[outs] - self.W[np.ix_(outs, cols)] @ f
        bound = 4.0 * np.sqrt(self.noise[outs]) + 1e-6
        self.noise[outs] += 0.01 * (np.minimum(error**2, bound**2) - self.noise[outs])
        self.W[np.ix_(outs, cols)] += np.outer(np.clip(error, -bound, bound), gain)
        P = (P - np.outer(gain, Pf)) / self.lam
        # Forgetting inflates the uncertainty of weights the data no longer pins down;
        # cap each at its value at birth so a long quiet spell cannot make them explode.
        cap = np.sqrt(np.minimum(1.0, self.p0 / np.maximum(np.diag(P), 1e-12)))
        P *= cap[:, None] * cap[None, :]
        self.P[np.ix_(cols, cols)] = 0.5 * (P + P.T)
        return error


# --------------------------------------------------------------------------- the brain


class Planner(Brain):
    def __init__(
        self,
        seed=0,
        horizon=25,  # ticks imagined ahead (0.5 s)
        block=5,  # ticks per piece of a random plan
        candidates=64,  # plans imagined per tick
        spread=0.3,  # how far new plans stray from the current one
        temperature=0.05,  # how much better (valence per tick) a plan must be to win clearly
        gamma=0.98,  # discount of later valence within a plan
        lam=0.999,  # forgetting of the forward model (memory of ~1000 ticks = 20 s)
        lam_valence=0.999,
        p0=10.0,
        probe=0.05,  # ongoing command noise that keeps the model identifiable
        babble=0.6,  # command noise for a motor the model knows nothing about
        granules=20,  # granule units per channel
        value=0.0,  # weight of a TD-learned value at the end of a plan; 0 = off (it hurt when on)
        value_gamma=0.98,
    ):
        super().__init__(seed)
        self.H, self.block, self.K = horizon, block, candidates
        self.spread, self.temperature, self.gamma = spread, temperature, gamma
        self.probe, self.babble = probe, babble
        self.value_weight, self.value_gamma = value, value_gamma
        self.board = Plugboard()
        self.granules = Granules(self.rng, granules)
        self.fwd_layout = Layout(forward_names, self.granules)
        self.val_layout = Layout(valence_names, self.granules)
        self.fwd = RLS(lam, p0)
        self.val = RLS(lam_valence, p0)
        self.value = RLS(lam_valence, p0)
        self.sizes = (0, 0, 0)
        self.plan = np.zeros((horizon, 0))
        self.history: list[np.ndarray] = []  # raw senses of the last three ticks
        self.last_u = np.zeros(0)
        self.prediction = None
        self.vstat = np.array([0.0, 1.0])  # running mean and variance of valence; order 1 at birth
        self.log = {"fwd_err": 0.0, "val_err": 0.0, "babble": 0.0}

    # ----------------------------------------------------------------- plugs

    def attach(self, port):
        self.board.attach(port)

    def detach(self, name):
        self.board.detach(name)

    def _channels(self, zmask, umask):
        return [("z", i) for i in np.flatnonzero(zmask)] + [("u", j) for j in np.flatnonzero(umask)]

    def _resize(self, zmask, umask):
        """Grow every model when a port is plugged in for the first time."""
        on = self._channels(zmask, umask)
        self.granules.grow(on)
        nz, nu, ng = self.board.sensor_size, self.board.motor_size, len(self.granules.inputs)
        if (nz, nu, ng) == self.sizes:
            return set(on)
        self.sizes = (nz, nu, ng)
        self.granules.locate(nz, nu)
        for layout in (self.fwd_layout, self.val_layout):
            layout.resize(nz, nu, ng)
        self.fwd.grow(nz, len(self.fwd_layout))
        self.val.grow(1, len(self.val_layout))
        self.value.grow(1, len(self.val_layout))
        self.plan = grown(self.plan, (self.H, nu))
        self.last_u = grown(self.last_u, (nu,))
        self.history = [grown(x, (nz,)) for x in self.history]
        return set(on)

    # ----------------------------------------------------------------- models

    def _fwd(self, z, d, u):
        return forward_values(z, d, u, self.granules(z, u))[..., self.fwd_layout.take]

    def _val(self, z):
        return valence_values(z)[..., self.val_layout.take]

    # ----------------------------------------------------------------- living

    def step(self, senses, valence, dt):
        zmask, umask = self.board.mask("sensor"), self.board.mask("actuator")
        on = self._resize(zmask, umask)
        nu = self.sizes[1]
        x = self.board.read(senses)
        self.history = (self.history + [x])[-3:]
        z, d, zp, dp = self._recent(zmask)
        fcols, vcols = self.fwd_layout.active(on), self.val_layout.active(on)
        outs = np.flatnonzero(zmask)

        # Learn what the last command did, and how it felt.
        if zp is not None:
            err = self.fwd.update(self._fwd(zp, dp, self.last_u), z - zp, fcols, outs)
            self.log["fwd_err"] += 0.01 * (np.mean(err**2) - self.log["fwd_err"])
            if self.value_weight:
                target = valence + self.value_gamma * float(self._val(z) @ self.value.W[0])
                self.value.update(self._val(zp), np.array([target]), vcols, np.array([0]))
        self.vstat[0] += 0.001 * (valence - self.vstat[0])
        self.vstat[1] += 0.001 * ((valence - self.vstat[0]) ** 2 - self.vstat[1])
        verr = self.val.update(self._val(z), np.array([valence]), vcols, np.array([0]))
        self.log["val_err"] += 0.01 * (float(verr[0] ** 2) - self.log["val_err"])

        # Plan, then send the first command with a probe on top.
        u = self._plan(z, d, zmask, umask) if nu else np.zeros(0)
        noise = self.probe + self.babble * self._unsure(z, d, u, umask)
        self.log["babble"] = float(np.mean(noise[umask])) if umask.any() else 0.0
        u = np.clip(u + noise * self.rng.standard_normal(nu), -1, 1) * umask
        self.last_u = u

        # Tell the bench what we expect to sense next.
        guess = x + self._fwd(z, d, u) @ self.fwd.W.T
        self.prediction = {p.name: guess[self.board.slots[p.name]] for p in self.board.plugged("sensor")}
        return self.board.write(u)

    def _recent(self, zmask):
        """Current and previous senses, and how they changed.

        Senses are used in their own units: every body here delivers numbers of order 1.
        (A running normalisation was tried and hurt: each time it moves, everything the
        models learned silently changes meaning.)
        """
        h = [np.clip(x, -LIMIT, LIMIT) * zmask for x in self.history]
        z = h[-1]
        d = h[-1] - h[-2] if len(h) > 1 else np.zeros_like(z)
        zp = h[-2] if len(h) > 1 else None
        dp = h[-2] - h[-3] if len(h) > 2 else np.zeros_like(z)
        return z, d, zp, dp

    def _unsure(self, z, d, u, umask):
        """Per motor, 0..1: how unsure the forward model still is about what that motor does.

        It is the model's uncertainty (P) about the predicted effect of moving the motor
        by one unit from here, relative to the uncertainty at birth.
        """
        out = np.zeros(len(umask))
        base = self._fwd(z, d, u)
        for j in np.flatnonzero(umask):
            step = u.copy()
            step[j] += 1.0
            g = self._fwd(z, d, step) - base
            out[j] = (g @ self.fwd.P @ g) / (self.fwd.p0 * (g @ g))
        return np.sqrt(np.clip(out, 0, 1))

    # ----------------------------------------------------------------- planning

    def _plan(self, z, d, zmask, umask):
        H, K, nu = self.H, self.K, len(umask)
        mean = np.concatenate([self.plan[1:], self.plan[-1:]])  # last tick's plan, one tick on
        pieces = -(-H // self.block)
        noise = self.rng.standard_normal((K, pieces, nu)).repeat(self.block, axis=1)[:, :H]
        plans = mean + self.spread * noise
        plans[0] = mean
        plans[1] = 0.0
        wild = K // 8  # some plans ignore the current one entirely: hold one random command
        plans[2 : 2 + wild] = self.rng.uniform(-1, 1, (wild, 1, nu))
        plans = np.clip(plans, -1, 1) * umask

        score = self._imagine(z, d, plans, zmask)
        # Plans whose scores differ by less than the temperature are averaged, not chosen
        # between: while the valence model knows nothing, every plan scores the same and
        # the brain keeps doing what it was doing instead of lurching after noise.
        ticks = (1 - self.gamma**self.H) / (1 - self.gamma)
        unit = self.temperature * ticks * np.sqrt(self.vstat[1] + 1e-2)
        weight = np.exp((score - score.max()) / unit)
        weight /= weight.sum()
        self.plan = np.einsum("k,khu->hu", weight, plans)
        return self.plan[0]

    def _imagine(self, z, d, plans, zmask):
        """Roll every plan out in the forward model and add up the valence it predicts."""
        K = len(plans)
        z = np.repeat(z[None], K, axis=0)
        d = np.repeat(d[None], K, axis=0)
        Wf, wv = self.fwd.W.T, self.val.W[0]
        score = np.zeros(K)
        for k in range(self.H):
            d = (self._fwd(z, d, plans[:, k]) @ Wf) * zmask
            z = np.clip(z + d, -LIMIT, LIMIT)
            score += self.gamma**k * (self._val(z) @ wv)
        if self.value_weight:
            score += self.value_weight * self.gamma**self.H * (self._val(z) @ self.value.W[0])
        return score

    def stats(self):
        return dict(self.log)


BRAIN = Planner
