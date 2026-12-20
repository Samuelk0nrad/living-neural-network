"""Steady: the planner, with models that stay sane for a whole life.

The same brain as `planner.py` (read that first): every tick it refits a forward model
(what my motors do to my senses) and a valence model (how good a moment feels), and
plans by imagining 64 short command sequences. The planner learns a body in minutes
and then, late in a life, sometimes gets worse: the arm decays over minutes, and after
a calm stretch one surprise can send the puck into a wall for good. Round 2 traced
this to how the two models learn, not to the planning. This brain repairs that.

1. A valence model that can say "far away" (`shape`, `ports`, `clip`). Besides a
   bounded curve per wire, it sees the length of every port's vector through bounded
   curves: closeness to a target is a length, which a sum of per-wire curves can only
   approximate (the leftover then gets explained by wires the brain can steer, such
   as the arm's posture). Imagined valence stays inside the range ever felt.
2. Weights that cannot drift (`ridge`). Forgetting fades old examples; here a prior
   "every weight is zero" is renewed at the same pace, so a weight the recent data no
   longer pins down returns to zero instead of wandering off (ridge forgetting).
3. Clean lessons (`clean`, `floor`, `tidy`). The forward model does not learn from
   ticks in which nothing moved at all (a body lying on the floor), from jumps no
   motor can make (a teleport, a target that jumps), or from the ticks around a plug;
   the error scale of a silent wire cannot shrink to nothing; and the learner's
   bookkeeping stays consistent when ports come and go.
4. (`stuck`, off by default) a way to notice being stuck and get out.

Every ingredient has a switch, so that each can be measured alone. `PARENT` (below)
switches them all off: that is the planner's arithmetic, identical up to rounding.
What each ingredient does is measured in research/branches/1.1-steady.md.
"""

from __future__ import annotations

import numpy as np

from ..api import Brain
from ..plugs import Plugboard, grown

LIMIT = 5.0  # imagined senses are clipped to +-5, so a bad model cannot run away
KNOTS = (-0.5, 0.0, 0.5)  # where the per-wire valence curves bend
SCALES = (0.1, 0.2, 0.4, 0.8, 1.6)  # lengths at which the per-port valence curves bend
RINGS = (0.25, 0.5, 1.0)  # Opus' per-port hinges |r - c| (ports="hinge")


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


def forward_names(nz, nu, ng, oneway=False):
    """Bias, senses, their last change, commands, every sense times every command, granules.

    The products let a motor's effect depend on the state (a thruster pushes along
    where the drone is tilted, a turn shifts what the eye sees). With `oneway` every
    command is two features, its push max(u, 0) and its pull max(-u, 0), each with its
    own products: one-way muscles (Fable's round-2 P2).
    """
    kinds = [("u+", "zu+"), ("u-", "zu-")] if oneway else [("u", "zu")]
    return (
        [("1",)]
        + [("z", i) for i in range(nz)]
        + [("d", i) for i in range(nz)]
        + [(ku, j) for ku, _ in kinds for j in range(nu)]
        + [(kz, i, j) for i in range(nz) for _, kz in kinds for j in range(nu)]
        + [("g", k) for k in range(ng)]
    )


def forward_values(z, d, u, g, oneway=False):
    if oneway:  # push and pull as separate features
        u = np.concatenate([np.maximum(u, 0.0), np.maximum(-u, 0.0)], axis=-1)
    zu = (z[..., :, None] * u[..., None, :]).reshape(*z.shape[:-1], -1)
    return np.concatenate([np.ones((*z.shape[:-1], 1)), z, d, u, zu, g], axis=-1)


class Valence:
    """The valence basis: what the valence model may say about a moment.

    Per wire (`shape`): bias, the sense itself, and a curve at each knot c. The parent
    used hinges |z - c| ("hinge"), which can make a cone or a bowl but grow without
    bound, so a model fitted near the target says absurd things about far away.
    "tanh" uses the bounded tanh((z - c) / 0.5) instead (a difference of two of them
    is a bump, so bowls and cones are still possible); "ramp" is its cheap hard-clipped
    version clip((z - c) / 0.5, -1, 1).

    Per port (`ports`): the length r = |z_port| of the port's vector, and bounded
    curves tanh(r / s) at a few scales s ("tanh"; "ramp" is min(r / s, 1)). "Close to
    the target" is a length: it needs all wires of a port at once. It uses nothing but
    the port boundaries; a port that is not an arrow (the arm's posture wires) gets a
    length too, which simply turns out not to matter. "hinge" is Opus' round-2
    version, r and |r - c| at a few rings c; "" switches the port features off.
    """

    def __init__(self, shape: str, ports: str):
        self.shape, self.ports = shape, ports
        self.groups: list[tuple[int, int]] = []  # slot range of every sensor port, in order of arrival
        self.lengths = np.zeros((0, 0))  # (senses, ports): sums the squares of a port's wires

    def resize(self, nz: int, groups: list[tuple[int, int]]) -> None:
        self.groups = list(groups) if self.ports else []
        self.lengths = np.zeros((nz, len(self.groups)))
        for g, (a, b) in enumerate(self.groups):
            self.lengths[a:b, g] = 1.0

    def names(self, nz):
        wire = [("1",)] + [("z", i) for i in range(nz)] + [(f"h{k}", i) for k in range(len(KNOTS)) for i in range(nz)]
        bends = RINGS if self.ports == "hinge" else SCALES
        port = [("r", a, b) for a, b in self.groups]
        port += [(f"r{k}", a, b) for k in range(len(bends)) for a, b in self.groups]
        return wire + port

    def __call__(self, z):
        lead = z.shape[:-1]
        x = z[..., None, :] - np.asarray(KNOTS)[:, None]
        if self.shape == "tanh":
            curves = np.tanh(x / 0.5)
        elif self.shape == "ramp":
            curves = np.clip(x / 0.5, -1.0, 1.0)
        else:
            curves = np.abs(x)
        parts = [np.ones((*lead, 1)), z, curves.reshape(*lead, -1)]
        if self.ports:
            r = np.sqrt((z * z) @ self.lengths)
            if self.ports == "hinge":
                bends = np.abs(r[..., None, :] - np.asarray(RINGS)[:, None])
            elif self.ports == "ramp":
                bends = np.minimum(r[..., None, :] / np.asarray(SCALES)[:, None], 1.0)
            else:
                bends = np.tanh(r[..., None, :] / np.asarray(SCALES)[:, None])
            parts += [r, bends.reshape(*lead, -1)]
        return np.concatenate(parts, axis=-1)


class Layout:
    """Keeps every feature in the column it got when it first appeared."""

    def __init__(self, granules):
        self.granules = granules
        self.order: list[tuple] = []  # names in order of appearance: column = position
        self.take = np.zeros(0, dtype=int)  # column -> position in the freshly computed vector
        self._cache = (None, None)

    def resize(self, fresh: list[tuple]):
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
        if kind in ("u", "u+", "u-"):
            return [("u", idx[0])]
        if kind in ("zu", "zu+", "zu-"):
            return [("z", idx[0]), ("u", idx[1])]
        if kind == "g":
            return list(self.granules.inputs[idx[0]])
        if kind.startswith("r"):  # a port's length: all its wires
            return [("z", i) for i in range(idx[0], idx[1])]
        return [("z", idx[0])]

    def active(self, on: set) -> np.ndarray:
        """Columns of the features whose channels are all plugged in right now."""
        key = frozenset(on)
        if self._cache[0] != key:
            cols = [c for c, name in enumerate(self.order) if all(ch in on for ch in self.channels(name))]
            self._cache = (key, np.array(cols, dtype=int))
        return self._cache[1]

    def spread(self, w, cols):
        """Weights in the order the features are computed, zero for the columns not in `cols`.

        `features @ spread(w)` is `features[take[cols]] @ w[cols]` without rearranging
        the (large) feature array.
        """
        out = np.zeros((len(self.order), *w.shape[1:]))
        out[self.take[cols]] = w[cols]
        return out

    def __len__(self):
        return len(self.order)


# --------------------------------------------------------------------------- learning


class RLS:
    """Recursive least squares with forgetting: y = W f, refitted after every example.

    `P` measures how unsure the brain still is about each weight. Forgetting (`lam` < 1)
    lets old examples fade so the model can follow a body that changes. Only the
    columns in use are touched, so what was learned about an unplugged device is kept.
    Errors far outside the usual range are clipped (at 4 times their running rms, but
    never below 4 * sqrt(`floor`)): a pole that is put back upright, or a target that
    jumps, should not wreck the model.

    Ridge forgetting (`ridge` > 0). Plain forgetting fades the data but nothing else, so
    a weight that the recent data no longer pins down (two wires that have moved in
    step for a minute, a situation not met for a while) keeps whatever value it had and
    drifts with every noisy update; the parent capped the uncertainty of such weights,
    which stops P from exploding but leaves the weights free. Here a prior "every weight
    is zero, with uncertainty p0" is renewed exactly as fast as the data fades, so the
    fit is a ridge regression on the recent past at every moment: where the data is
    rich it wins, where it has faded the weight returns to zero. The prior is fed in as
    one virtual example per tick, "weight r is 0", on a rotating column r with strength
    ridge * (1 - lam) * n / p0, so that every column receives (1 - lam) / p0 per tick on
    average, which is what the data loses (Kulhavy 1987; Neon's round-2 test).

    `shrink` > 0 is Opus' alternative (shrinkage after MacKay's ARD): every tick each
    weight w moves towards zero by the fraction shrink / (w^2 + shrink), so small
    weights fade and large ones stay.
    """

    def __init__(self, lam: float, p0: float, ridge=0.0, floor=0.0, shrink=0.0, tidy=False):
        self.lam, self.p0, self.ridge, self.floor, self.shrink, self.tidy = lam, p0, ridge, floor, shrink, tidy
        self.W = np.zeros((0, 0))
        self.P = np.zeros((0, 0))
        self.noise = np.zeros(0)  # running mean squared error per output
        self.turn = 0  # the column the ridge prior visits next
        self.block = None  # the columns in use at the last update

    def grow(self, outputs: int, columns: int):
        old = self.P.shape[0]
        self.P = grown(self.P, (columns, columns))
        self.P[range(old, columns), range(old, columns)] = self.p0
        self.W = grown(self.W, (outputs, columns))
        self.noise = grown(self.noise, (outputs,), 1.0)

    def update(self, f, y, cols, outs):
        """Learn from one example; `cols` and `outs` are the columns and outputs in use."""
        whole = len(cols) == len(self.P)
        if self.tidy and not whole and (self.block is None or not np.array_equal(cols, self.block)):
            self._separate(cols)
        self.block = cols
        P = self.P if whole else self.P[np.ix_(cols, cols)]
        W = self.W[np.ix_(outs, cols)]
        f = f[cols]
        Pf = P @ f
        gain = Pf / (self.lam + f @ Pf)
        error = y[outs] - W @ f
        bound = 4.0 * np.sqrt(np.maximum(self.noise[outs], self.floor)) + 1e-6
        self.noise[outs] += 0.01 * (np.minimum(error**2, bound**2) - self.noise[outs])
        W += np.outer(np.clip(error, -bound, bound), gain)
        P = (P - np.outer(gain, Pf)) / self.lam
        if self.ridge:
            r = self.turn % len(cols)
            self.turn += 1
            alpha = self.ridge * (1 - self.lam) * len(cols) / self.p0
            p = P[:, r].copy()
            k = alpha * p / (1 + alpha * p[r])
            W -= np.outer(W[:, r], k)
            P -= np.outer(k, p)
        else:
            # Forgetting inflates the uncertainty of weights the data no longer pins down;
            # cap each at its value at birth so a long quiet spell cannot make them explode.
            cap = np.sqrt(np.minimum(1.0, self.p0 / np.maximum(np.diag(P), 1e-12)))
            P *= cap[:, None] * cap[None, :]
        if self.shrink:
            W *= 1 - self.shrink / (W**2 + self.shrink)
        self.W[np.ix_(outs, cols)] = W
        P = 0.5 * (P + P.T)
        if whole:
            self.P = P
        else:
            self.P[np.ix_(cols, cols)] = P
        return error

    def _separate(self, cols):
        """Forget what links the columns in use to the others.

        Updating only the block of P that belongs to the columns in use, while the
        entries that link it to the unplugged columns stay as they were, can leave the
        whole P inconsistent (no longer a covariance), which matters the moment the
        other device comes back (Astra's round-2 code note). Cutting those links keeps
        both blocks valid and treats the two sets of weights as independent.
        """
        rest = np.setdiff1d(np.arange(len(self.P)), cols)
        self.P[np.ix_(cols, rest)] = 0.0
        self.P[np.ix_(rest, cols)] = 0.0


# --------------------------------------------------------------------------- the brain


class Steady(Brain):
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
        lam_valence=0.9999,  # forgetting of the valence model (~10000 ticks = 200 s)
        p0=10.0,  # prior uncertainty of a forward weight
        p0_valence=1.0,  # prior uncertainty of a valence weight
        probe=0.05,  # ongoing command noise that keeps the model identifiable
        babble=0.6,  # command noise for a motor the model knows nothing about
        granules=20,  # granule units per channel
        # --- the repairs; see the module docstring
        shape="tanh",  # per-wire valence curves: "tanh" (bounded), "ramp", or "hinge" (the parent's)
        ports="tanh",  # per-port length features: "tanh", "ramp", "hinge" (Opus') or "" (none)
        clip=True,  # imagined valence stays inside the range ever felt
        ridge=1.0,  # strength of the ridge prior renewed by forgetting; 0 = the parent's cap
        shrink=0.0,  # Opus' shrinkage of valence weights (e.g. 1e-4); 0 = off
        clean=True,  # no forward lessons from frozen ticks, jumps and plugs
        jump=10.0,  # a change this many times a wire's usual change (and > 0.1) is a jump
        floor=1e-4,  # least mean squared error a wire's error scale may shrink to
        tidy=True,  # keep the learner's bookkeeping consistent when ports come and go
        stuck=0.0,  # strength of the stuck alarm; 0 = off
        tumble=False,  # run and tumble while all plans look alike
        rest=0.02,  # with tumble: chance per tick of a new command while valence is not improving
        patience=25,  # with tumble: ticks of alike plans before the brain starts running
        oneway=False,  # push and pull of every motor as separate forward features
    ):
        super().__init__(seed)
        self.H, self.block, self.K = horizon, block, candidates
        self.spread, self.temperature, self.gamma = spread, temperature, gamma
        self.probe, self.babble = probe, babble
        self.clip, self.clean, self.jump, self.stuck, self.tidy = clip, clean, jump, stuck, tidy
        self.board = Plugboard()
        self.granules = Granules(self.rng, granules)
        self.basis = Valence(shape, ports)
        self.fwd_layout = Layout(self.granules)
        self.val_layout = Layout(self.granules)
        self.fwd = RLS(lam, p0, ridge=ridge, floor=floor, tidy=tidy)
        self.val = RLS(lam_valence, p0_valence, ridge=ridge, floor=floor, shrink=shrink, tidy=tidy)
        self.sizes = (0, 0, 0)
        self.plan = np.zeros((horizon, 0))
        self.history: list[np.ndarray] = []  # raw senses of the last three ticks
        self.jumped = [False, False]  # was the last / the one before a jump (clean)
        self.dscale = np.zeros(0)  # running mean square of every sense's change per tick
        self.replugged = True  # ports changed since the last tick
        self.last_u = np.zeros(0)
        self.prediction = None
        self.vstat = np.array([0.0, 1.0])  # running mean and variance of valence; order 1 at birth
        self.felt = np.array([np.inf, -np.inf])  # lowest and highest valence ever felt
        self.alarm = 0.0  # the stuck alarm, 0..1
        self.flat, self.flat_long = 0.0, 0.0  # how alike the plans scored: last tick, last five seconds
        self.slow = np.zeros(2)  # valence averaged over a minute and over two seconds (stuck)
        self.tumble, self.rest, self.patience, self.oneway = tumble, rest, patience, oneway
        self.running = False  # run and tumble: holding one command instead of planning
        self.alike = 0  # ticks in a row in which all plans scored alike
        self.held = np.zeros(0)  # the command held while running
        self.felt_lately: list[float] = []  # valence of the last 26 ticks
        self.trend, self.jitter = 0.0, 0.0  # valence change over half a second; usual change per tick
        self.log = {"fwd_err": 0.0, "val_err": 0.0, "babble": 0.0, "skipped": 0.0, "alarm": 0.0, "wv_norm": 0.0,
                    "running": 0.0}

    # ----------------------------------------------------------------- plugs

    def attach(self, port):
        self.board.attach(port)
        self._replug()

    def detach(self, name):
        self.board.detach(name)
        self._replug()

    def _replug(self):
        self.replugged = True
        if self.clean:  # the senses before and after a plug are not one body moving
            self.history = []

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
        groups = [(s.start, s.stop) for name, s in self.board.slots.items() if self.board.ports[name].kind == "sensor"]
        self.basis.resize(nz, groups)
        self.fwd_layout.resize(forward_names(nz, nu, ng, self.oneway))
        self.val_layout.resize(self.basis.names(nz))
        self.fwd.grow(nz, len(self.fwd_layout))
        self.val.grow(1, len(self.val_layout))
        self.plan = grown(self.plan, (self.H, nu))
        self.last_u = grown(self.last_u, (nu,))
        self.held = grown(self.held, (nu,))
        self.history = [grown(x, (nz,)) for x in self.history]
        self.dscale = grown(self.dscale, (nz,))
        return set(on)

    # ----------------------------------------------------------------- models

    def _fwd(self, z, d, u, cols):
        """The forward model's features, only the columns in `cols`."""
        return forward_values(z, d, u, self.granules(z, u), self.oneway)[..., self.fwd_layout.take[cols]]

    def _val(self, z, cols):
        """The valence model's features, only the columns in `cols`."""
        return self.basis(z)[..., self.val_layout.take[cols]]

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
        fresh, self.replugged = self.replugged, False
        # Plans use only the features of devices plugged in now (`tidy`); the parent also
        # used the stale weights of unplugged ones.
        if not self.tidy:
            fcols, vcols = np.arange(len(self.fwd_layout)), np.arange(len(self.val_layout))
            learn_f, learn_v = self.fwd_layout.active(on), self.val_layout.active(on)
        else:
            learn_f, learn_v = fcols, vcols

        # Learn what the last command did, and how it felt.
        if zp is not None and self._worth_learning(z, zp, zmask):
            err = self.fwd.update(self._fwd(zp, dp, self.last_u, slice(None)), z - zp, learn_f, outs)
            self.log["fwd_err"] += 0.01 * (np.mean(err**2) - self.log["fwd_err"])
        self.vstat[0] += 0.001 * (valence - self.vstat[0])
        self.vstat[1] += 0.001 * ((valence - self.vstat[0]) ** 2 - self.vstat[1])
        if not (self.clean and fresh):  # the valence handed over with a plug may belong to the old body
            verr = self.val.update(self._val(z, slice(None)), np.array([valence]), learn_v, np.array([0]))
            self.log["val_err"] += 0.01 * (float(verr[0] ** 2) - self.log["val_err"])
            self.felt = np.array([min(self.felt[0], valence), max(self.felt[1], valence)])
        if self.stuck:
            self._watch_stuck(valence)
        if self.tumble:
            self._watch_trend(valence)

        # Plan, then send the first command with a probe on top.
        u = self._plan(z, d, zmask, umask, fcols, vcols) if nu else np.zeros(0)
        noise = self.probe + self.babble * self._unsure(z, d, u, umask, fcols)  # (push, pull) x motors
        if self.stuck:
            noise = noise + 0.4 * self.stuck * self.alarm
        self.log["babble"] = float(np.mean(noise[:, umask])) if umask.any() else 0.0
        kick = self.rng.standard_normal(nu)
        u = np.clip(u + np.where(kick > 0, noise[0], noise[1]) * kick, -1, 1) * umask
        self.last_u = u

        # Tell the bench what we expect to sense next.
        guess = x + self._fwd(z, d, u, fcols) @ self.fwd.W[:, fcols].T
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
        if self.clean and len(h) < 3:
            zp = None  # learn only once the change before the last is known too
        return z, d, zp, dp

    def _worth_learning(self, z, zp, zmask):
        """Does the change from zp to z say something about what the motors do?

        Not if nothing moved at all (a body lying on the floor after a crash, frozen
        while the motors still push: the parent learned "motors do nothing" from it),
        and not if a wire jumped further in one tick than it usually moves in ten (the
        body put back upright, a target that jumps: no motor did that). A jump spoils
        two lessons: the one whose target it is and the next, which sees it as the last
        change. Small wires that wake up after a long silence are not jumps: a change
        must also exceed 0.1 (senses come in units of order 1).
        """
        if not self.clean:
            return True
        change = np.abs(z - zp)[zmask]
        frozen = change.max(initial=0.0) <= 1e-9
        jump = bool(np.any(change > np.maximum(self.jump * np.sqrt(self.dscale[zmask]), 0.1)))
        if not frozen:
            self.dscale[zmask] += 0.001 * (np.minimum(change, 1.0) ** 2 - self.dscale[zmask])
        self.jumped = [jump, self.jumped[0]]
        good = not (frozen or jump or self.jumped[1])
        self.log["skipped"] += 0.001 * ((not good) - self.log["skipped"])
        return good

    def _unsure(self, z, d, u, umask, fcols):
        """Per motor, 0..1: how unsure the forward model still is about what that motor does.

        It is the model's uncertainty (P) about the predicted effect of moving the motor
        by one unit from here, relative to the uncertainty at birth. Two rows: pushing
        (+1) and pulling (-1). They differ only with one-way muscles (`oneway`), where a
        motor that has pushed against a wall for a while is still sure about pushing
        but babbles again in the direction it has not used.
        """
        out = np.zeros((2, len(umask)))
        whole = len(fcols) == len(self.fwd.P)
        P = self.fwd.P if whole else self.fwd.P[np.ix_(fcols, fcols)]
        base = self._fwd(z, d, u, fcols)
        for j in np.flatnonzero(umask):
            for row, sign in enumerate((1.0, -1.0) if self.oneway else (1.0,)):
                step = u.copy()
                step[j] += sign
                g = self._fwd(z, d, step, fcols) - base
                out[row, j] = (g @ P @ g) / (self.fwd.p0 * (g @ g))
        if not self.oneway:
            out[1] = out[0]
        return np.sqrt(np.clip(out, 0, 1))

    # ----------------------------------------------------------------- stuck

    def _watch_stuck(self, valence):
        """The stuck alarm (Opus' round-2 P1, after the brain's noradrenaline system).

        It rises when every imagined plan scores about the same (`flat`, from the last
        plan) and either things have just got worse than over the last minute, or the
        plans have been flat for a while; it falls otherwise, with a time constant of
        two seconds. While it is up, the brain lets go of its current plan, searches
        wider and probes harder (see `_plan` and `step`).
        """
        self.slow += np.array([1 / 3000, 1 / 100]) * (valence - self.slow)
        low = float(np.clip((self.slow[0] - self.slow[1]) / np.sqrt(self.vstat[1] + 1e-2), 0, 1))
        self.flat_long += (self.flat - self.flat_long) / 250
        self.alarm += 0.01 * (self.flat * max(low, self.flat_long) - self.alarm)
        self.log["alarm"] += 0.001 * (self.alarm - self.log["alarm"])

    def _watch_trend(self, valence):
        """Run and tumble (Fable's round-2 P3): is valence getting better or worse lately?"""
        self.felt_lately = (self.felt_lately + [valence])[-26:]
        if len(self.felt_lately) > 1:
            self.jitter += 0.01 * (abs(self.felt_lately[-1] - self.felt_lately[-2]) - self.jitter)
            self.trend += 0.1 * ((self.felt_lately[-1] - self.felt_lately[0]) - self.trend)

    def _run_or_tumble(self, spread, umask):
        """When every plan scores alike, stop asking the model and act like a bacterium.

        After half a second in which the plans' scores differ by less than the
        temperature, hold one random command; keep it while valence improves, pick a
        new one with probability 0.1 per tick while it worsens by more than its usual
        tick-to-tick change, and with probability `rest` while it does neither (Fable's
        version had no `rest`: a command that holds the body in a place where valence
        is flat, far from the target or against a wall, was then kept for good). Plan
        again once the scores differ by twice the temperature. The models keep
        learning all along, so the moves also teach the forward model what the motors
        do where it had stopped believing it.
        """
        if self.running and spread > 2:
            self.running = False
        elif not self.running:
            self.alike = self.alike + 1 if spread < 1 else 0
            if self.alike >= self.patience:
                self.running, self.alike = True, 0
                self.held = self.rng.uniform(-1, 1, len(umask)) * umask
        elif self.trend < self.jitter and self.rng.random() < (0.1 if self.trend < -self.jitter else self.rest):
            self.held = self.rng.uniform(-1, 1, len(umask)) * umask
        self.log["running"] += 0.001 * (self.running - self.log["running"])
        return self.running

    # ----------------------------------------------------------------- planning

    def _plan(self, z, d, zmask, umask, fcols, vcols):
        H, K, nu = self.H, self.K, len(umask)
        n = min(self.stuck * self.alarm, 1.0)  # 0 unless the stuck alarm is on and up
        mean = np.concatenate([self.plan[1:], self.plan[-1:]])  # last tick's plan, one tick on
        mean *= 1 - n
        pieces = -(-H // self.block)
        noise = self.rng.standard_normal((K, pieces, nu)).repeat(self.block, axis=1)[:, :H]
        plans = mean + self.spread * (1 + 2 * n) * noise
        plans[0] = mean
        plans[1] = 0.0
        wild = min(round(K / 8 * (1 + 3 * n)), K - 2)  # some plans ignore the current one: hold one random command
        plans[2 : 2 + wild] = self.rng.uniform(-1, 1, (wild, 1, nu))
        plans = np.clip(plans, -1, 1) * umask

        score = self._imagine(z, d, plans, zmask, fcols, vcols)
        # Plans whose scores differ by less than the temperature are averaged, not chosen
        # between: while the valence model knows nothing, every plan scores the same and
        # the brain keeps doing what it was doing instead of lurching after noise.
        ticks = (1 - self.gamma**self.H) / (1 - self.gamma)
        unit = self.temperature * ticks * np.sqrt(self.vstat[1] + 1e-2)
        weight = np.exp((score - score.max()) / unit)
        weight /= weight.sum()
        self.flat = 1 - float(np.clip(np.std(score) / unit, 0, 1))
        self.plan = np.einsum("k,khu->hu", weight, plans)
        if self.tumble and self._run_or_tumble(np.std(score) / unit, umask):
            self.plan[:] = self.held
        return self.plan[0]

    def _imagine(self, z, d, plans, zmask, fcols, vcols):
        """Roll every plan out in the forward model and add up the valence it predicts."""
        K = len(plans)
        z = np.repeat(z[None], K, axis=0)
        d = np.repeat(d[None], K, axis=0)
        Wf = self.fwd_layout.spread(self.fwd.W.T, fcols)
        wv = self.val_layout.spread(self.val.W[0], vcols)
        self.log["wv_norm"] = float(np.linalg.norm(wv))
        low, high = self.felt if self.clip and self.felt[0] <= self.felt[1] else (-np.inf, np.inf)
        score = np.zeros(K)
        for k in range(self.H):
            u = plans[:, k]
            d = (forward_values(z, d, u, self.granules(z, u), self.oneway) @ Wf) * zmask
            z = np.clip(z + d, -LIMIT, LIMIT)
            score += self.gamma**k * np.clip(self.basis(z) @ wv, low, high)
        return score

    def stats(self):
        return dict(self.log)


# The options that turn every repair off: `uv run -m lab.bench "steady:<PARENT>"` is the
# planner (the same arithmetic; the sums run in another order, so the two lives part
# ways after a few hundred ticks through rounding alone).
PARENT = dict(shape="hinge", ports="", clip=False, ridge=0.0, p0_valence=10.0, lam_valence=0.999,
              clean=False, floor=0.0, tidy=False)

BRAIN = Steady
