"""Reflex2: a learned loop that holds the body, and carries out what the brain above asks.

The parent layer (`reflex.py`, branch 1.3) learns by itself a loop that keeps a body steady
under another brain: it finds falls, the rest pose, a model of how the motors move that pose,
and a linear-quadratic regulator on it. There the inner brain's commands were pushes added to
the motors, and the loop pushed back like a spring: a full request moved the quadcopter at
about 0.1 m/s. This layer keeps the parent's machinery (falls, pose, own trials, model, loop,
forecast check and let-go, see `reflex.py`) and changes what a request is.

1. **A request picks a pose to hold.** The model `change(t+1) = c + M x + a change + B0 u(t) +
   B1 u(t-1)` says which poses can be held with a constant command: a pose offset `x` (from rest)
   whose change can be cancelled by a motor offset `du`. Per pose, the best motor offset is
   `du = -Ru+ Rx x` with `Rx = M / (1 - a)` and `Ru = (B0 + B1) / (1 - a)` (row-wise); what remains,
   `E x = (Rx - Ru Ru+ Rx) x`, is the drift the motors cannot cancel: the cost of holding `x`.
   The family of poses the loop offers is the set of directions the motors can reach under the
   loop within one second (the reachability Gramian `W` of the closed loop over 50 ticks), per
   unit of holding cost: the top `m` solutions (m = number of motor wires) of
   `W s = lambda (E'E + flat) s`, made orthonormal. In the quadcopter these come out as: drift
   one way with a matching tilt, drift the other way, turning, another height. Request wire `j`
   then asks for the pose `reach * S[:, j]` and the motor offset `reach * U[:, j]` with
   `U = -Ru+ Rx S`. The loop holds `[x - x_ref, change, u_prev - trim - u_ff]` instead of
   `[x, change, u_prev - trim]`: a steady request gives a steady movement, the opposite request
   the opposite one, no request gives rest. Requests are averaged briefly (rate 0.2 per tick, so
   quick random tries cancel and a steady request is there within a few tenths of a second),
   limited to length 1, and fade where the body is far from the asked pose.
2. **The meaning of a request lasts.** The family is looked at again whenever the model is
   replaced and every 30 s. A new basis is turned to be as close as possible to the old one
   (the best rotation, as in Procrustes) and the request directions move only 20 % of the way
   to it per look.
3. **Reach is earned.** How far a full request moves the held pose (`reach`, raw sense units)
   starts at 0.05, grows by 1 % per second while the loop holds the body up, is at most 0.3, and
   shrinks by 30 % at every fall that was the brain's doing.
4. **The brain's falls and the loop's falls are kept apart.** A fall while the loop holds is
   the brain's if the requests averaged over two seconds were pushing (length above 0.2) and
   the body was where they put it (no pose wire off the asked pose by more than half the
   model's width, averaged over about half a second). Otherwise the loop lost the pose by itself:
   it is questioned, at most once a minute. The motors are tried again after that rescue (half
   a second of small random pushes, as after the first falls), and a model fitted on the larger
   set of trials replaces the old one only if it forecasts the held flight at least as well.
5. **No endless trials.** A body whose rescues never give a pose (16 rescues: 6 to choose
   it and 10 more), or whose trials with a pose never give a model (750 trial ticks since the
   last model), gets no more trials (`reflex_trials_stopped` in `stats()`).
6. **A slow correction** of the motor commands (integral, rate 0.003 along the loop's own
   gains, at most 0.05) removes the model's bias at the asked pose, as in the parent.

The layer passes commands through until it detects a rescue. A false alarm can still
trigger a short motor trial, even in a body that never falls.
"""

from __future__ import annotations

import numpy as np

from ..layers import Layer
from ..plugs import Plugboard


def _grow(a: np.ndarray, n: int, fill: float = 0.0) -> np.ndarray:
    return np.concatenate([a, np.full(n - len(a), fill)]) if len(a) < n else a


class Samples:
    """A ring buffer of transitions: senses z(t), change d(t), next change y = d(t+1), commands u(t), u(t-1)."""

    def __init__(self, size: int, nz: int, nu: int):
        self.size, self.count = size, 0
        self.z, self.d, self.y = np.zeros((size, nz)), np.zeros((size, nz)), np.zeros((size, nz))
        self.u, self.up = np.zeros((size, nu)), np.zeros((size, nu))

    def add(self, z, d, y, u, up):
        k = self.count % self.size
        self.z[k], self.d[k], self.y[k], self.u[k], self.up[k] = z, d, y, u, up
        self.count += 1

    def __len__(self):
        return min(self.count, self.size)

    def since(self, count: int) -> "Samples":
        """A new buffer holding only the samples added after the first `count`."""
        fresh = Samples(self.size, self.z.shape[1], self.u.shape[1])
        for row in zip(*self.take(first=max(0, len(self) - (self.count - count)))):
            fresh.add(*row)
        return fresh

    def take(self, first: int = 0, stop: int | None = None):
        """Samples in time order, oldest first, from index `first` up to `stop` (negative: from the end)."""
        n = len(self)
        order = np.arange(self.count - n, self.count) % self.size
        order = order[first:stop]
        return self.z[order], self.d[order], self.y[order], self.u[order], self.up[order]


class Reflex2(Layer):
    def __init__(
        self,
        seed=0,
        inner="planner",
        still=0.02,  # a channel is still if it changes by less than this share of its usual change
        stillness=0.9,  # share of channels that must be still for the body to count as frozen
        freeze=10,  # ticks of stillness that make a freeze (0.2 s)
        jump=9.0,  # mean squared change, in units of the usual change, that counts as a jump
        hurt=0.1,  # a freeze hurts if its valence is within this share of the felt range from the worst
        falls=3,  # falls before the reflex may engage
        reproducible=0.25,  # posture channel: spread at rescue / spread in motion below this
        releases=6,  # rescues needed to pick the posture channels
        width=0.3,  # ticks this far from rest (per channel, raw units) teach the model less
        window=3000,  # learning samples kept, each for free and for held movement (one minute)
        refit=100,  # ticks between refits (2 s)
        validate=250,  # newest samples a new model must predict at least as well as the old one
        enough=100.0,  # weighted samples needed before a model is trusted
        ridge=1e-3,  # ridge on the model weights, relative to each feature's own spread
        lag_max=0.9,  # largest own-change term in the model
        q_pose=1.0,  # cost of being away from rest
        q_rate=0.01,  # cost of moving
        own_only=True,  # fit the model only on the layer's own trials (commands that do not follow the senses)
        settle_ticks=5,  # ticks after a jump of the senses (being put down) before a tick teaches anything
        learn_held=False,  # also fit the model on ticks in which the loop held (closed-loop data)
        effort=0.1,  # cost of correcting
        discount=0.995,  # per tick, in the regulator's cost
        unstable=3.0,  # needed if a disturbance at rest grows this much within a second
        held=1.5,  # a loop is accepted if by its model a disturbance is at most this much after `settle` ticks
        settle=150,  # ticks after which a disturbance must have died down (3 s)
        near=0.5,  # take over only while the body is this close to rest (Gaussian closeness, 0..1)
        smooth=0.2,  # requests are averaged with this rate per tick (1: used as they come)
        reach=0.05,  # how far a full request moves the pose the loop holds, at first (raw units)
        reach_max=0.3,  # ... and at most (the width of the region the model was learned in)
        reach_min=0.02,  # ... and at least
        grow=0.01,  # reach grows by this share per second while the loop holds the body up
        shrink=0.7,  # reach is multiplied by this at a fall that a request caused
        fresh=False,  # at a let-go, reach starts again from its first value (a new loop earns its own)
        pushing=0.2,  # a fall counts as caused by a request if the request averaged this share of reach before it ...
        lost=0.5,  # ... and the body was where the requests put it (no pose channel off by more than this share of `width`)
        question=3000,  # after a fall that was the loop's own doing, try the motors again (more data for the next model), at most once in this many ticks (0: never)
        give_up=10,  # rescues beyond those that pick the pose after which a body without a pose gets no more trials (and 3x as many trials without a model)
        blend=0.2,  # a new look at the family moves the request directions only this far
        leak=0.0005,  # per tick, the motor correction fades back toward zero (it cannot wind up)
        family_every=1500,  # ticks between new looks at which poses the body can hold (30 s)
        family_flat=0.25,  # in that look, holding cost is floored at this share of its mean (data decide below it)
        family_from="reach",  # "reach": what the motors can reach within `horizon` ticks; "held": where the held body was seen
        horizon=50,  # ticks over which reachability is counted (1 s)
        correct="loop",  # "famloop": correct the miss along the family the way the loop pushes; "loop": correct the motors along the loop's own gains; "family": along the family coordinates
        explore=0.1,  # size of the own random pushes while trying the motors after a rescue
        trial=25,  # ticks the motors are tried alone after a rescue, while there is no loop (0.5 s)
        integral=0.003,  # rate of the slow correction of the motor commands toward the requested pose
        bias=0.05,  # largest correction of the motor commands
        keep=True,  # after letting go, keep the data unless the failed model misreads the free movement too
        alarm=25.0,  # forecast error, in units of its usual size, that counts as failing
        patience=0.2,  # rate of the running forecast error that is compared with the alarm
    ):
        super().__init__(seed, inner)
        self.still, self.stillness, self.freeze, self.jump, self.hurt = still, stillness, freeze, jump, hurt
        self.falls_needed, self.reproducible, self.releases_needed = falls, reproducible, releases
        self.width, self.window, self.refit, self.validate = width, window, refit, validate
        self.enough, self.ridge, self.lag_max = enough, ridge, lag_max
        self.q_pose, self.q_rate, self.effort, self.discount = q_pose, q_rate, effort, discount
        self.learn_held = learn_held
        self.own_only, self.settle_ticks = own_only, settle_ticks
        self.since_jump = 0
        self.unstable, self.held_max, self.near = unstable, held, near
        self.settle = settle
        self.explore, self.trial, self.smooth = explore, trial, smooth
        self.reach, self.reach_max, self.reach_min = reach, reach_max, reach_min
        self.reach_start, self.fresh = reach, fresh
        self.grow, self.shrink, self.pushing_share = grow, shrink, pushing
        self.lost, self.question = lost, question
        self.questioning = False  # trying the motors after a fall the loop caused (the loop waits until the trial ends)
        self.questioned_at = -10**9  # tick of the last questioning
        self.miss = 0.0  # running largest miss of the held pose against the requested one, in units of `width`
        self.family_every, self.family_flat = family_every, family_flat
        self.give_up, self.blend, self.leak = give_up, blend, leak
        self.trials = 0  # ticks of own motor trials over the life
        self.blind_trials = 0  # ... of them with a pose but no model since the last model was adopted
        self.family_from, self.horizon, self.correct = family_from, horizon, correct
        self.steady_ask = np.zeros(0)  # the requests averaged over two seconds: babble cancels, a steady push stays
        self.family = None  # the poses the loop can hold: set-point directions S, motor offsets U, correction map
        self.basis = None  # posture channels, request slots and their directions at the last fit
        self.pushing = 0.0  # running share of reach that the requests asked for
        self.brain_falls = self.loop_falls = 0
        self.testing = 0  # ticks left of trying the motors alone
        self.integral, self.bias_max, self.alarm, self.patience = integral, bias, alarm, patience
        self.keep = keep
        self.suspect = None  # after a let-go: the failed model and the evidence on it

        self.board = Plugboard()
        self.changed = True  # ports changed: the model must be rebuilt
        self.tick = 0
        # Senses, and how much each channel usually changes and where it usually is.
        self.last = None
        self.moving = 0  # ticks counted into the statistics
        self.usual = np.zeros(0)  # running mean square change per channel (moving ticks)
        self.mean = np.zeros(0)  # running mean and variance of each channel (moving ticks)
        self.var = np.zeros(0)
        self.vmin, self.vmax = np.inf, -np.inf
        # Freezes and rescues.
        self.run = 0  # frozen ticks in a row
        self.run_valence = 0.0
        self.pending = None  # a candidate rescue: (pose, freeze length, freeze valence)
        self.falls = 0
        self.rel_n = 0
        self.rel_mean = np.zeros(0)
        self.rel_m2 = np.zeros(0)
        self.rel_low = self.rel_high = np.zeros(0)  # lowest and highest reading of each sense at rescues
        self.posture = None  # indices of posture channels in the sense vector
        # Recent ticks, for delayed and checked learning, and the stored samples.
        self.recent: list[dict] = []
        self.free = self.holding = None  # samples taken without and with the loop
        self.tried = None  # samples of the layer's own trials
        # The model and the loop.
        self.model = None
        self.gain = None
        self.ready = False  # a loop is there and needed
        self.engaged = False
        self.needed = None  # None = not known yet, else whether a disturbance at rest grows
        self.bias = np.zeros(0)
        self.failing = 0.0  # running forecast error, in units of its usual size
        self.letgo = 0
        self.engaged_ticks = 0
        self.acted = 0  # ticks in which the layer sent something else than the inner brain
        self.log = {"engaged": 0.0, "falls": 0.0, "letgo": 0.0, "fit_skill": 0.0, "growth": 0.0, "held": 0.0,
                    "forecast": 0.0, "posture": 0.0, "weight": 0.0, "adopted": 0.0,
                    "last_trial_tick": 0.0}  # one-based, zero if the layer never tried the motors

    # ----------------------------------------------------------------- plugs

    def attach(self, port):
        self.board.attach(port)
        self.changed = True
        self.inner.attach(port)

    def detach(self, name):
        self.board.detach(name)
        self.changed = True
        self.inner.detach(name)

    def _rebuild(self):
        """Ports came or went: keep what is known about the senses, relearn the loop."""
        nz = self.board.sensor_size
        self.usual = _grow(self.usual, nz)
        self.mean = _grow(self.mean, nz)
        self.var = _grow(self.var, nz)
        self.rel_mean = _grow(self.rel_mean, nz)
        self.rel_m2 = _grow(self.rel_m2, nz)
        self.rel_low = _grow(self.rel_low, nz)
        self.rel_high = _grow(self.rel_high, nz)
        if self.last is not None:
            self.last = _grow(self.last, nz)
        self.vector = np.zeros(nz, dtype=bool)
        for port in self.board.plugged("sensor"):
            if port.modality == "vector":
                self.vector[self.board.slots[port.name]] = True
        self.zmask = self.board.mask("sensor")
        self.umask = self.board.mask("actuator")
        # A jump on the old ports cannot confirm a rescue on the new ones. In
        # particular, its pose vector can be shorter than the new plugboard.
        self.pending = None
        self.recent = []
        self._forget()
        self.changed = False

    def _forget(self):
        """Drop the model and its data; the loop lets go until it has learned again."""
        self.free = self.holding = self.tried = None
        self.suspect = None
        self._drop_loop()

    def _drop_loop(self):
        self.model = None
        self.gain = None
        self.ready = False
        self.engaged = False
        self.needed = None
        self.failing = 0.0
        self.bias = np.zeros(self.board.motor_size)
        self.asked = np.zeros(self.board.motor_size)
        self.family = None
        self.log["engaged"] = 0.0

    def _let_go(self):
        """The loop's forecasts kept failing: let go. Whether the body itself changed (a reversed
        or weakened motor) or the loop was merely poor is decided afterwards, from how well the
        failed model forecasts the free movement that follows."""
        self.letgo += 1
        self.log["letgo"] = float(self.letgo)
        if self.fresh:
            self.reach = min(self.reach, self.reach_start)
        if self.free is not None and self.keep:
            self.suspect = {"model": self.model, "since": self.free.count, "tried": self.tried.count, "sum": 0.0, "weight": 0.0}
            self.holding = Samples(self.window, self.holding.z.shape[1], self.holding.u.shape[1])  # held by the old loop
            self._drop_loop()
        else:
            self._forget()

    def _judge(self, z, d, y, u, up):
        """Add one free sample's evidence on whether the failed model still describes the body."""
        m = self.suspect["model"]
        w = float(self._weights((z[m["posture"]] - m["pose_rest"])[None, :])[0])
        e2 = (y[m["channels"]] - self._predict(m, z, d, u, up)) ** 2 / m["noise"]
        self.suspect["sum"] += w * min(float(np.mean(e2)), 1e4)
        self.suspect["weight"] += w

    # ----------------------------------------------------------------- living

    def step(self, senses, valence, dt):
        if self.changed:
            self._rebuild()
        self.tick += 1
        z = self.board.read(senses)
        self.vmin, self.vmax = min(self.vmin, valence), max(self.vmax, valence)
        frozen, jumped = self._watch(z, valence)
        d = z - self.last if self.last is not None else np.zeros_like(z)
        self.since_jump = 0 if (jumped or self.last is None) else self.since_jump + 1
        entry = {"z": z, "d": d, "frozen": frozen, "jump": jumped or self.last is None, "settled": self.since_jump >= self.settle_ticks}
        self.recent = (self.recent + [entry])[-4:]
        self.last = z
        self._learn()
        if self.tick % self.refit == 0 and self.posture is not None:
            self._fit()
        if self.tick % self.family_every == 0 and self.model is not None:
            self._family()

        commands = self.inner.step(senses, valence, dt)
        wanted = self._vector(commands)
        if self.ready and not self.engaged and not (self.questioning and self.testing > 0) and not frozen and self._closeness(z) >= self.near:
            self.engaged = True  # take over while the body is near rest, not in the middle of a tumble
            self.failing = 0.0
            self.usual_error = self.model["noise"].copy()
            self.bias = np.zeros(self.board.motor_size)
            self.asked = np.zeros(self.board.motor_size)
            self.miss = 0.0
            self.log["engaged"] = 1.0
        if self.engaged:
            self.engaged_ticks += 1
            # Down: frozen in pain (lying after a fall). A body held perfectly still is frozen too, but up.
            down = frozen and valence <= self.vmin + self.hurt * (self.vmax - self.vmin)
            u = self._hold(z, wanted, down)
        elif self.testing > 0 and not frozen:
            # Just put back after a fall, and no loop yet: try the motors alone for a moment,
            # small random pushes around the best guess of trim, while the body is near rest.
            self.testing -= 1
            self.trials += 1
            self.log["last_trial_tick"] = float(self.tick)
            self.blind_trials += self.posture is not None and self.model is None
            base = self.gain["trim"] if self.gain is not None else np.zeros(len(wanted))
            u = np.clip(base + self.explore * self.rng.choice([-1.0, 1.0], len(wanted)), -1, 1) * self.umask
            self.recent[-1]["own"] = True
        else:
            self.recent[-1].update(u=wanted, held=False)
            return commands  # untouched: exactly the inner brain
        self.recent[-1].update(u=u, held=self.engaged)
        self.acted += 1
        return self.board.write(u)

    def _vector(self, commands):
        u = np.zeros(self.board.motor_size)
        if isinstance(commands, dict):
            for port in self.board.plugged("actuator"):
                c = commands.get(port.name)
                if c is not None:
                    c = np.asarray(c, dtype=float)
                    if c.shape == (port.size,) and np.all(np.isfinite(c)):
                        u[self.board.slots[port.name]] = np.clip(c, -1, 1)
        return u

    def _closeness(self, z):
        """1 at the rest pose, falling off like a Gaussian of `width` per posture channel."""
        p = self.model["posture"]
        return float(np.exp(-0.5 * np.sum(((z[p] - self.model["pose_rest"]) / self.width) ** 2)))

    # ----------------------------------------------------------------- falls and rescues

    def _watch(self, z, valence):
        """Is the body frozen, did the senses jump, and was that a fall followed by a rescue?"""
        if self.last is None:
            return False, True
        on = self.zmask
        d = (z - self.last) * on
        rms = np.sqrt(self.usual)
        alive = on & (rms > 1e-9)  # channels that have been seen to move
        frozen = jumped = False
        if alive.sum() >= 2:
            still = np.abs(d[alive]) <= self.still * rms[alive]
            frozen = bool(still.mean() >= self.stillness)
            size = float(np.mean((d[alive] / rms[alive]) ** 2))
            jumped = (not frozen) and self.moving > 50 and size > self.jump

        # A freeze that ends in a jump may be a rescue; it is one if the body then moves.
        if self.pending is not None:
            pose, length, felt = self.pending
            self.pending = None
            if frozen:  # something in the world changed during the freeze (a target moved): still frozen
                self.run, self.run_valence = length, felt
            elif felt <= self.vmin + self.hurt * (self.vmax - self.vmin):
                self._rescued(pose)
        if frozen:
            self.run += 1
            self.run_valence += (valence - self.run_valence) / self.run
        else:
            if self.run >= self.freeze and jumped:
                self.pending = (z.copy(), self.run, self.run_valence)
            self.run = 0
            self.run_valence = 0.0
            # How much each channel usually changes (big jumps clipped), and where it usually is.
            self.moving += 1
            rate = max(0.001, 1.0 / self.moving)
            d2 = np.where(self.usual > 0, np.minimum(d**2, 25.0 * self.usual), d**2)
            self.usual += rate * (d2 - self.usual) * on
            if not jumped:
                delta = (z - self.mean) * on
                self.mean += rate * delta
                self.var += rate * (delta * (z - self.mean) - self.var) * on
        return frozen, jumped

    def _rescued(self, pose):
        questioned = False
        self.questioning = False  # a fall during the trial of a questioning ends it: the loop takes over again at once
        if self.engaged:
            # A fall while the loop held. If the requests were pushing and the body was where they put
            # it, the brain above steered it down: the reach of a request shrinks. Otherwise it was the
            # loop's own doing (it lost the pose it was asked to hold): the loop is questioned, the
            # motors are tried again after this rescue, and a model fitted on more trials replaces the
            # old one if it forecasts the held flight at least as well.
            if self.pushing > self.pushing_share and self.miss < self.lost:
                self.brain_falls += 1
                self.reach = max(self.reach_min, self.reach * self.shrink)
            else:
                self.loop_falls += 1
                questioned = bool(self.question) and self.tick - self.questioned_at >= self.question
        # Trials only where falls can teach something: not in a body whose rescues never give a pose,
        # nor in one whose trials never gave a model of how the motors move that pose.
        if self.posture is None and self.rel_n >= self.releases_needed + self.give_up:
            self.log["trials_stopped"] = 1.0
        elif self.model is None and self.blind_trials >= 3 * self.give_up * self.trial:
            self.log["trials_stopped"] = 1.0
        elif questioned:
            self.engaged = False
            self.log["engaged"] = 0.0
            self.testing = self.trial
            self.questioning = True
            self.questioned_at = self.tick
        elif not self.engaged and self.needed is not False:
            self.testing = self.trial
        self.falls += 1
        self.log["falls"] = float(self.falls)
        self.rel_n += 1
        delta = pose - self.rel_mean
        self.rel_mean += delta / self.rel_n
        self.rel_m2 += delta * (pose - self.rel_mean)
        self.rel_low = pose.copy() if self.rel_n == 1 else np.minimum(self.rel_low, pose)
        self.rel_high = pose.copy() if self.rel_n == 1 else np.maximum(self.rel_high, pose)
        if self.rel_n >= self.releases_needed:
            # Chosen again at every rescue, by the whole range of what a sense read at rescues: a
            # sense that read the same at the first rescues only because the world had not changed
            # yet (a target that had not moved) drops out at the first rescue after the change.
            spread = self.rel_high - self.rel_low
            moving = np.sqrt(np.maximum(self.var, 0.0))
            keep = self.vector & self.zmask & (moving > 1e-6) & (spread <= self.reproducible * moving)
            self.posture = np.flatnonzero(keep) if keep.any() else None
            self.log["posture"] = float(keep.sum())

    # ----------------------------------------------------------------- learning

    def _learn(self):
        """Store the transition two ticks back, once the tick after it shows it was not a crash."""
        if len(self.recent) < 4:
            return
        before, prev, now, after = self.recent[-4:]
        if "u" not in before or "u" not in prev:
            return
        if before["frozen"] or prev["frozen"] or now["frozen"] or after["frozen"] or prev["jump"] or now["jump"]:
            return
        if self.free is None:
            nz, nu = len(prev["z"]), len(prev["u"])
            self.free, self.holding = Samples(self.window, nz, nu), Samples(self.window, nz, nu)
            self.tried = Samples(self.window, nz, nu)
        sample = (prev["z"], prev["d"], now["d"], prev["u"], before["u"])
        (self.holding if prev["held"] else self.free).add(*sample)
        if prev.get("own") and before.get("own") and prev["settled"]:
            self.tried.add(*sample)  # the layer's own experiment, the body settled after being put down
        if self.suspect is not None and not prev["held"]:
            self._judge(*sample)
        if self.model is not None:
            self._check(*sample)

    def _predict(self, model, z, d, u, up):
        """A model's forecast of the posture's next change (works on one sample or many)."""
        p = model["channels"]
        x = z[..., p] - model["rest"]
        return model["c"] + x @ model["M"].T + model["a"] * d[..., p] + u @ model["B0"].T + up @ model["B1"].T

    def _check(self, z, d, y, u, up):
        """Compare the model's forecast with what happened; let go when it keeps failing.

        Failing means: much worse than the model usually does while it holds (a slow running
        mean square error per channel, never below the error of the fit itself).
        """
        error2 = (y[self.model["channels"]] - self._predict(self.model, z, d, u, up)) ** 2
        noise = self.model["noise"]
        score = min(float(np.mean(error2 / noise)), 1e4)
        self.log["forecast"] += 0.01 * (min(score, 100.0) - self.log["forecast"])
        if not self.engaged:
            return  # far from rest a linear model is expected to be wrong; it is judged while it holds
        usual = np.maximum(self.usual_error, noise)
        self.failing += self.patience * (min(float(np.mean(error2 / usual)), 1e4) - self.failing)
        self.usual_error += 0.002 * (np.minimum(error2, self.alarm * usual) - self.usual_error)
        if self.failing > self.alarm:
            self._let_go()

    def _samples(self, held_stop=None):
        """All stored samples, free ones and held ones (the held ones up to `held_stop`), and how much each counts."""
        parts, weights = [], []
        buffers = ((self.free, None), (self.holding, held_stop)) if self.learn_held else ((self.free, None),)
        if self.own_only:
            buffers = ((self.tried, None),) + buffers[1:]
        for buffer, stop in buffers:
            part = buffer.take(stop=stop)
            if len(part[0]):
                parts.append(part)
                weights.append(self._weights(part[0][:, self.posture] - self.rel_mean[self.posture]))
        if not parts:
            return None
        # While the loop holds, the commands follow the senses and teach little about what the
        # motors do; those samples together never count more than the free ones.
        if len(parts) == 2:
            weights[1] *= min(1.0, weights[0].sum() / max(weights[1].sum(), 1e-12))
        data = [np.concatenate([p[k] for p in parts]) for k in range(5)]
        return data, np.concatenate(weights)

    def _fit(self):
        if self.free is None:
            return
        if self.suspect is not None:
            evidence = self.suspect
            if evidence["weight"] < 0.5 * self.enough:
                return  # not yet enough free movement to judge the failed model by
            self.suspect = None
            if evidence["sum"] / evidence["weight"] > self.alarm:  # the body changed: forget the old one
                self.free = self.free.since(evidence["since"])
                self.tried = self.tried.since(evidence["tried"])
                self.log["relearned"] = self.log.get("relearned", 0.0) + 1
        channels = self._channels()
        pose = np.isin(channels, self.posture)
        rest = np.where(pose, self.rel_mean[channels], self.mean[channels])
        # A model that is in use must earn its replacement: the newcomer is fitted without the
        # newest samples and must predict them at least as well.
        newest = self.holding if self.engaged else (self.tried if self.own_only else self.free)
        same = self.model is not None and np.array_equal(self.model["channels"], channels)
        check = same and len(newest) > 2 * self.validate
        if self.engaged and same and not check:
            return  # a loop that holds is only replaced by one checked on what it held
        found = self._samples(held_stop=-self.validate if check and self.engaged else None)
        if found is None:
            return
        data, w = found
        if check and not self.engaged:
            data, w = [a[: -self.validate] for a in data], w[: -self.validate]
        model = self._model(channels, rest, w, *data)
        if model is None:
            return
        model.update(posture=self.posture, pose_rest=self.rel_mean[self.posture].copy())
        gain = self._regulator(model)
        if gain is None:
            return
        if check:
            recent = newest.take(first=-self.validate)
            if self._error(model, *recent) > self._error(self.model, *recent):
                return
        if self.engaged and (self.model is None or not np.array_equal(model["channels"], self.model["channels"])):
            self.usual_error = model["noise"].copy()  # a loop on other channels: judged afresh
            self.failing = 0.0
        self.model, self.gain = model, gain
        self.blind_trials = 0
        self.log.pop("trials_stopped", None)
        self._family()
        self.needed = gain["growth"] > self.unstable
        self.ready = bool(self.needed and self.falls >= self.falls_needed)
        self.log["adopted"] += 1.0
        self.log["growth"] = gain["growth"]
        if not self.ready and self.engaged:
            self.engaged = False
            self.log["engaged"] = 0.0

    def _channels(self):
        """The channels the model forecasts: the posture."""
        return self.posture

    def _weights(self, x):
        return np.exp(-0.5 * np.sum((x / self.width) ** 2, axis=1))

    def _error(self, model, z, d, y, u, up):
        """Weighted forecast error of a model on some samples, per channel relative to the spread of the change."""
        w = self._weights(z[:, model["posture"]] - model["pose_rest"]) + 1e-12
        p = model["channels"]
        err = y[:, p] - self._predict(model, z, d, u, up)
        spread = (w @ (y[:, p] - (w @ y[:, p]) / w.sum()) ** 2) / w.sum() + 1e-12
        return float(np.mean((w @ err**2) / w.sum() / spread))

    def _model(self, p, rest, w, z, d, y, u, up):
        """Weighted ridge regression of the next change of every posture channel."""
        x = z[:, p] - rest
        d, y = d[:, p], y[:, p]
        count, n, m = len(x), len(p), u.shape[1]
        total = float(w.sum())
        self.log["weight"] = total
        if total < self.enough:
            return None
        common = np.concatenate([np.ones((count, 1)), x, u, up], axis=1)  # without the own change
        F = common.shape[1] + 1
        cw = common * w[:, None]
        G = common.T @ cw
        scale = np.concatenate([np.diag(G), [0.0]])
        c, M, a = np.zeros(n), np.zeros((n, n)), np.zeros(n)
        B0, B1 = np.zeros((n, m)), np.zeros((n, m))
        noise, skill = np.zeros(n), np.zeros(n)
        for i in range(n):
            own = d[:, i]
            gram = np.empty((F, F))
            gram[:-1, :-1] = G
            cross = cw.T @ own
            gram[:-1, -1] = gram[-1, :-1] = cross
            gram[-1, -1] = float(own @ (w * own))
            rhs = np.concatenate([cw.T @ y[:, i], [float(own @ (w * y[:, i]))]])
            scale[-1] = gram[-1, -1]
            reg = self.ridge * scale + 1e-9 * total
            reg[0] = 0.0
            beta = np.linalg.solve(gram + np.diag(reg), rhs)
            # A lag decays: an own-change term of 1 or more is a channel driven by something
            # the model does not see, and would make the regulator chase it with huge gains.
            a[i] = np.clip(beta[-1], -self.lag_max, self.lag_max)
            c[i], M[i] = beta[0], beta[1 : 1 + n]
            B0[i], B1[i] = beta[1 + n : 1 + n + m], beta[1 + n + m : -1]
            resid = y[:, i] - common @ beta[:-1] - own * a[i]
            noise[i] = max(float(w @ resid**2) / total, 1e-12)
            spread = float(w @ (y[:, i] - (w @ y[:, i]) / total) ** 2) / total
            skill[i] = 1.0 - noise[i] / max(spread, 1e-12)
        self.log["fit_skill"] = float(np.mean(skill))
        return {"channels": p, "rest": rest, "c": c, "M": M, "a": a, "B0": B0, "B1": B1, "noise": noise, "skill": skill}

    def _regulator(self, model):
        """Trim and a linear-quadratic regulator from the fitted model."""
        c, M, a, B0, B1 = model["c"], model["M"], model["a"], model["B0"], model["B1"]
        n, m = B0.shape
        Bs = B0 + B1
        trim = np.linalg.lstsq(Bs, -c, rcond=None)[0]
        if not np.all(np.isfinite(trim)):
            return None
        trim = np.clip(trim, -1, 1)
        D = np.diag(a)
        S = 2 * n + m
        A = np.zeros((S, S))
        A[:n, :n] = np.eye(n) + M
        A[:n, n : 2 * n] = D
        A[:n, 2 * n :] = B1
        A[n : 2 * n, :n] = M
        A[n : 2 * n, n : 2 * n] = D
        A[n : 2 * n, 2 * n :] = B1
        B = np.zeros((S, m))
        B[:n] = B0
        B[n : 2 * n] = B0
        B[2 * n :] = np.eye(m)
        # How much a disturbance of the pose grows within a second if nobody corrects it.
        growth = float(np.linalg.norm(np.linalg.matrix_power(A, 50)[:n, :n], 2))
        self.log["growth_seen"] = growth
        Q = np.diag(np.concatenate([np.full(n, self.q_pose), np.full(n, self.q_rate), np.zeros(m)]))
        R = self.effort * np.eye(m)
        # Discounted, so that directions the motors cannot reach (and that the cost still
        # sees) do not make the iteration run away.
        P = Q.copy()
        for _ in range(300):
            K = np.linalg.solve(R + self.discount * B.T @ P @ B, self.discount * B.T @ P @ A)
            P = Q + self.discount * A.T @ P @ (A - B @ K)
            P = 0.5 * (P + P.T)
        if not np.all(np.isfinite(K)):
            return None
        closed = A - B @ K
        # Accept the loop if by its own model it is stable and a disturbance of the pose, measured
        # in each channel's own spread, has not grown three seconds later.
        radius = float(np.abs(np.linalg.eigvals(closed)).max())
        later = np.linalg.matrix_power(closed, self.settle)
        spread = np.sqrt(np.maximum(self.var[model["channels"]], 1e-12))
        block = later[:n, :n] / spread[:, None] * spread[None, :]
        held = float(np.linalg.norm(block, 2))
        self.log["held"] = held
        self.log["radius"] = radius
        if not np.isfinite(held) or held > self.held_max or radius >= 1.0:
            return None
        # Where a constant change of the motor commands finally takes the pose under the loop.
        dc = np.linalg.solve(np.eye(S) - closed, B)[:n]
        return {"K": K, "trim": trim, "growth": growth, "held": held, "dc": dc, "n": n, "A": A, "B": B}

    # ----------------------------------------------------------------- holding

    def _family(self):
        """The poses the loop can hold, one per request channel.

        A pose `x` (offset from rest) can be held with a constant command if its next change is
        zero: `M x + (B0 + B1) du = 0` (with the own-change terms, in steady units). For any pose the
        best motor offset is `du = -Bu+ Mx x`; what remains, `E x`, is the change the motors cannot
        cancel: its holding cost. The model alone is not trusted for the slow part of this (its
        data are half-second trials, in which drift hardly shows), so rank directions by
        how easily the loop can reach them per unit of holding cost. By default the
        numerator is the closed-loop reachability Gramian. The alternative "held"
        uses the spread of past half-second means. Keep the basis aligned when the
        same posture channels and request slots are still connected.
        """
        mdl, g = self.model, self.gain
        if mdl is None or g is None:
            return
        n, m = g["n"], len(g["trim"])
        slots = np.flatnonzero(self.umask)[:n]
        if not len(slots):
            self.family = None
            return
        lag = 1.0 / (1.0 - mdl["a"])
        Rx, Ru = lag[:, None] * mdl["M"], lag[:, None] * (mdl["B0"] + mdl["B1"])
        best = np.linalg.pinv(Ru, rcond=1e-3) @ Rx
        E = Rx - Ru @ best
        cost = E.T @ E
        cost += self.family_flat * max(np.trace(cost) / n, 1e-12) * np.eye(n)
        p = mdl["channels"]
        spread = None
        if self.family_from == "reach":
            # How far the motors can move each direction of the pose within `horizon` ticks, under the loop.
            A, B = g["A"], g["B"]
            closed = A - B @ g["K"]
            W, power = np.zeros_like(A), np.eye(len(A))
            for _ in range(self.horizon):
                PB = power @ B
                W += PB @ PB.T
                power = closed @ power
            spread = W[:n, :n] + 1e-12 * np.eye(n)
        elif self.holding is not None and len(self.holding) >= 1000:
            x = self.holding.take()[0][:, p] - mdl["rest"]
            k = len(x) // 25
            blocks = x[: 25 * k].reshape(k, 25, n).mean(axis=1)
            spread = np.cov(blocks.T) + 1e-9 * np.eye(n)
        if spread is None:
            spread = np.diag(np.maximum(self.var[p], 1e-9))
        low = np.linalg.cholesky(cost)
        inv = np.linalg.inv(low)
        w, Y = np.linalg.eigh(inv @ spread @ inv.T)
        S = inv.T @ Y[:, -len(slots):]
        S, _ = np.linalg.qr(S)  # an orthonormal basis of the family (raw units)
        if self.basis is not None and np.array_equal(self.basis[0], p) and np.array_equal(self.basis[1], slots):
            old = self.basis[2]
            u, _, vt = np.linalg.svd(S.T @ old)
            S = S @ (u @ vt)  # the turn of the new basis closest to the old one
            # ... and only part of the way there: the meaning of a request drifts slowly, never jumps.
            self.log["family_turn_raw"] = 1.0 - float(np.mean(np.abs(np.sum(S * old, axis=0))))
            S, R = np.linalg.qr((1 - self.blend) * old + self.blend * S)
            S = S * np.sign(np.diag(R))[None, :]
            turn = 1.0 - float(np.mean(np.abs(np.sum(S * old, axis=0))))
            self.log["family_turn"] = turn
            self.log["family_turn_max"] = max(self.log.get("family_turn_max", 0.0), turn)
        self.basis = (p.copy(), slots, S)
        self.log["family_cost"] = float(np.mean(np.linalg.norm(E @ S, axis=0)))
        # There may be fewer independent poses than motor wires. Keep every motor
        # available to the regulator, but reserve zero columns for unused requests
        # and for slots left behind by a disconnected actuator.
        if len(slots) < m:
            padded = np.zeros((n, m))
            padded[:, slots] = S
            S = padded
        U = -best @ S
        H = S.T @ g["dc"]  # how a lasting change of the commands moves each family coordinate
        self.family = {"S": S, "U": U, "Hinv": np.linalg.pinv(H, rcond=0.05), "channels": p.copy(),
                       "request_mask": np.isin(np.arange(m), slots) if len(slots) < m else None}

    def _hold(self, z, wanted, down):
        g, mdl, fam = self.gain, self.model, self.family
        n = g["n"]
        p = mdl["channels"]
        x = z[p] - mdl["rest"]
        d = self.recent[-1]["d"][p] if not self.recent[-1]["jump"] else np.zeros(n)
        up = self.recent[-2]["u"] if len(self.recent) > 1 and "u" in self.recent[-2] else g["trim"]
        # The brain above asks for a pose: its requests are averaged briefly (quick random tries
        # cancel, a steady request is there within a few tenths of a second), at most one reach long.
        self.asked += self.smooth * (wanted - self.asked)
        if fam is not None and fam["request_mask"] is not None:
            self.asked *= fam["request_mask"]
        r = self.asked / max(1.0, float(np.linalg.norm(self.asked)))
        if fam is None:
            xo, uo = np.zeros(n), np.zeros(len(r))
        else:
            xo, uo = self.reach * (fam["S"] @ r), self.reach * (fam["U"] @ r)
            # Far from where the loop wants the body (pushed, or just put back), the request waits.
            near = float(np.exp(-0.5 * np.sum(((x - xo) / self.width) ** 2)))
            xo, uo = near * xo, near * uo
        if not down:
            self.miss += 0.05 * (float(np.max(np.abs(x - xo))) / self.width - self.miss)
            if len(self.steady_ask) != len(r):
                self.steady_ask = np.zeros(len(r))
            self.steady_ask += 0.01 * (r * (fam is not None) - self.steady_ask)
            self.pushing = float(np.linalg.norm(self.steady_ask))
            self.reach = min(self.reach_max, self.reach * (1.0 + self.grow / 50.0))
            if fam is not None and self.correct == "family":
                # A slow correction moves the held pose onto the requested one, whatever the model
                # gets wrong about which poses can be held (and removes its bias at rest).
                miss = fam["S"].T @ (x - xo)
                self.bias = np.clip(self.bias - self.integral * fam["Hinv"] @ miss, -self.bias_max, self.bias_max)
            elif fam is not None and self.correct == "famloop":
                # Only the miss along the family, pushed the way the loop itself would push it.
                S = fam["S"]
                step = self.integral * g["K"][:, :n] @ (S @ (S.T @ (x - xo)))
                self.bias = np.clip((1 - self.leak) * self.bias - step, -self.bias_max, self.bias_max)
            elif self.correct == "loop":
                step = self.integral * g["K"][:, :n] @ (x - xo)
                self.bias = np.clip(self.bias - step, -self.bias_max, self.bias_max)
        self.target_pose = xo
        state = np.concatenate([x - xo, d, up - g["trim"] - uo])
        u = g["trim"] + uo + self.bias - g["K"] @ state
        return np.clip(u, -1, 1) * self.umask

    def stats(self):
        out = dict(self.inner.stats())
        self.log["engaged_share"] = self.engaged_ticks / max(self.tick, 1)
        self.log["acted_share"] = self.acted / max(self.tick, 1)
        self.log.update(reach=self.reach, brain_falls=float(self.brain_falls), loop_falls=float(self.loop_falls), trials=float(self.trials))
        out.update({f"reflex_{k}": v for k, v in self.log.items()})
        return out


BRAIN = Reflex2
