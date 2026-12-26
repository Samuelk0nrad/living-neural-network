"""Two sealed test bodies for one frozen comparison of controllers. Written 25 December 2026.

CONTRACT
    body = make(index, seed)       index is 0 or 1, seed is any integer >= 0. Every seed draws a new body:
                                   other physical constants, other goals, other wiring.
    body.motors                    number of motors. The same for every seed of one index.
    body.observation               1-D float64 array, read only, finite. Its length is the same for every seed of one index.
                                   The order and the sign of the entries are drawn per seed. Nothing says what an entry means.
    body.step(action, ticks=2)     hold one command (one number per motor, clipped to [-1, 1]) for `ticks` physical ticks of
                                   20 ms and return the mean reward of these ticks, always within [-1, 1].
                                   The order and the direction of the motors are drawn per seed as well.
    body.crashes                   failures so far. It stays 0 on a body that cannot fail.
    body.active_ticks              ticks under control so far. The pause after a failure does not count.
    body.active_reward             sum of the rewards of those ticks. Divide by active_ticks for the reward while active.
    body.expert(goal=True)         test-only reference that sees the true state and constants. It returns a command in the public
                                   format for the present moment and changes nothing. With goal=False it keeps the body safe
                                   and ignores the goal.
A controller may receive only observation, motors and the reward. Everything else is for the evaluator.
A body never ends and is never reset from outside. A motor delay belongs to the evaluator. The file uses no clock, no files, no
network and no global random state. The same index, seed and commands always give the same numbers.

INTENDED READING, written before any trained controller was scored here
    Body 0 is near transfer. Like the generated rigs in the coverage study it must lean before it can travel, but its motors do
    different jobs, one of them acts through the other, the first push goes the wrong way, and distances and speeds are measured
    from the leaning craft. A gain here says that the lesson was the lean and not the drone.
    Body 1 is far transfer. It has no lean, no hover and no failure. It shares only the wider idea of changing one thing (height)
    to move another (place), and which height helps differs per seed. A gain here says that the lesson was wider than flight.
    A gain counts only if the controller is also better than zero commands. On body 0 give failures per minute of active time and
    the reward while active, next to expert(goal=False), because that pilot never fails and still ignores the goal.
    No difference on both bodies means that practice taught only what it contained. Two bodies cannot show general ability.

LIMITS OF USE
    Do not train, tune or choose anything on these bodies. The author used the seeds in CALIBRATION, please use others.

    python -B bundle.py test          checks of the contract
    python -B bundle.py calibrate     reference scores on the calibration seeds, with and without a 40 ms late command
"""

import math

import numpy as np

DT, SUBSTEPS = 0.02, 4
H = DT / SUBSTEPS
CALIBRATION = range(770000000, 770000256)


class _Draw:
    """Uniform numbers only, so the values do not depend on how a NumPy version shapes other distributions."""

    def __init__(self, *key):
        self._rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261225, *key])))

    def u(self, lo, hi):
        return lo + (hi - lo) * float(self._rng.random())

    def sign(self):
        return -1.0 if self._rng.random() < 0.5 else 1.0

    def order(self, n):
        return np.argsort(self._rng.random(n), kind="stable")

    def signs(self, n):
        return np.where(self._rng.random(n) < 0.5, -1.0, 1.0)


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class _Body:
    motors = 2
    crashes, active_ticks, active_reward = 0, 0, 0.0
    _paused = False

    def __init__(self, index, seed):
        wire = _Draw(index, seed, 3)
        self._made, self._goals = _Draw(index, seed, 1), _Draw(index, seed, 2)
        self._order, self._sign = wire.order(self.SENSORS), wire.signs(self.SENSORS)
        self._port, self._flip = wire.order(self.motors), wire.signs(self.motors)
        self._clock, self._until = 0, 0
        self._build(self._made)
        self._new_goal()
        self._launch()

    @property
    def observation(self):
        x = (np.array(self._read(), dtype=np.float64) * self._sign)[self._order]
        x.setflags(write=False)
        return x

    def _public(self, u):
        """Physical motor values to the anonymous command format."""
        out = np.zeros(self.motors)
        for k in range(self.motors):
            out[self._port[k]] = self._flip[k] * _clip(u[k], -1.0, 1.0)
        return out

    def step(self, action, ticks=2):
        a = np.asarray(action, dtype=np.float64)
        if a.shape != (self.motors,) or not np.isfinite(a).all():
            raise ValueError(f"Expected {self.motors} finite motor commands")
        if isinstance(ticks, bool) or not isinstance(ticks, (int, np.integer)) or ticks < 1:
            raise ValueError("Expected a positive whole number of ticks")
        u = [_clip(float(self._flip[k] * a[self._port[k]]), -1.0, 1.0) for k in range(self.motors)]
        total = 0.0
        for _ in range(int(ticks)):
            self._clock += 1
            if self._clock >= self._until:
                self._new_goal()
            waiting = self._paused
            r = self._tick(u)
            total += r
            if not waiting:
                self.active_ticks += 1
                self.active_reward += r
        return total / int(ticks)

    def expert(self, goal=True):
        return self._public(self._pilot(goal))


class _Jet(_Body):
    """A small craft that stands on one engine. One motor sets the thrust, the other swivels the nozzle at the bottom.

    The nozzle turns the craft, and the craft's lean decides where the thrust pushes. A swivel first pushes the craft the wrong
    way, and it does nothing without thrust. All directions are measured from the leaning craft itself.
    """

    SENSORS = 10
    WALL, ROOF, LEAN, REST, SCALE = 2.4, 3.4, 1.25, 40, 0.8

    @property
    def _paused(self):
        return self.rest > 0

    def _build(self, d):
        self.g = d.u(8.5, 11.0)
        self.top = d.u(1.75, 2.15) * self.g  # largest thrust per mass
        self.arm = d.u(3.0, 6.0)  # turning per thrust
        self.swivel = d.u(0.24, 0.34)  # rad
        self.trim = d.u(-0.15, 0.15)  # the nozzle is mounted a little askew
        self.lag, self.slew = d.u(0.05, 0.12), d.u(0.03, 0.08)
        self.drag, self.spin_drag = d.u(0.1, 0.5), d.u(0.2, 1.2)

    def _launch(self):
        self.x, self.z, self.vx, self.vz, self.a, self.w = 0.0, 1.6, 0.0, 0.0, 0.0, 0.0
        self.thrust, self.nozzle, self.rest = self.g, 0.0, 0

    def _new_goal(self):
        self.gx, self.gz = self._goals.u(-1.5, 1.5), self._goals.u(0.7, 2.6)
        self._until = self._clock + int(self._goals.u(7.0, 12.0) / DT)

    def _read(self):
        s, c = math.sin(self.a), math.cos(self.a)
        dx, dz = self.gx - self.x, self.gz - self.z
        return (
            s, c, self.w / 4,
            (self.vx * c - self.vz * s) / 2.5, (self.vx * s + self.vz * c) / 2.5,
            (dx * c - dz * s) / 2, (dx * s + dz * c) / 2,
            min(self.z / max(c, 0.3), 5.0) / 3,
            self.nozzle / self.swivel, self.thrust / self.top,
        )

    def _tick(self, u):
        if self.rest:
            self.rest -= 1
            if not self.rest:
                self._launch()
            return -1.0
        power, angle = self.top * (u[0] + 1) / 2, self.swivel * _clip(u[1] + self.trim, -1.0, 1.0)
        for _ in range(SUBSTEPS):
            self.thrust += (power - self.thrust) * H / self.lag
            self.nozzle += (angle - self.nozzle) * H / self.slew
            self.w += (-self.thrust * self.arm * math.sin(self.nozzle) - self.spin_drag * self.w) * H
            self.a += self.w * H
            push = self.a + self.nozzle
            self.vx += (self.thrust * math.sin(push) - self.drag * self.vx) * H
            self.vz += (self.thrust * math.cos(push) - self.g - self.drag * self.vz) * H
            self.x += self.vx * H
            self.z += self.vz * H
        if abs(self.x) > self.WALL or not 0.05 < self.z < self.ROOF or abs(self.a) > self.LEAN:
            self.crashes += 1
            self.rest = self.REST
            return -1.0
        return 2 * math.exp(-math.hypot(self.gx - self.x, self.gz - self.z) / self.SCALE) - 1

    GAINS = (2.4, 2.5, 18.0, 6.5, 0.4)

    def _law(self, dx, dz, vx, vz, a, w, thrust, g, top, arm, swivel, trim, spin_drag):
        kp, kd, ka, kw, lean = self.GAINS
        ax, az = _clip(kp * dx - kd * vx, -5.0, 5.0), _clip(kp * dz - kd * vz, -4.0, 5.0)
        want = _clip(math.atan2(ax, g + az), -lean, lean)
        power = (g + az) / max(math.cos(a), 0.6)
        turn = ka * (want - a) - kw * w + spin_drag * w
        angle = math.asin(_clip(-turn / (arm * max(thrust, 0.4 * g)), -0.5, 0.5))
        return 2 * power / top - 1, angle / swivel - trim

    def _pilot(self, goal):
        gx, gz = (self.gx, self.gz) if goal else (0.0, 1.6)
        return self._law(gx - self.x, gz - self.z, self.vx, self.vz, self.a, self.w, self.thrust,
                         self.g, self.top, self.arm, self.swivel, self.trim, self.spin_drag)


class _Drifter(_Body):
    """A balloon that must stay above a marked place. The wind blows one way high up and the other way low down.

    One motor changes the lift, slowly. The other is a small propeller, much weaker than the wind. Nothing can fail, but a balloon
    that does not mind its height is blown to the edge.
    """

    SENSORS = 7
    EDGE, TOP, SCALE = 3.0, 3.0, 0.9

    def _build(self, d):
        self.calm = d.u(1.15, 1.85)  # the height without wind
        self.wind = d.sign() * d.u(1.4, 2.1)
        self.depth = d.u(0.7, 1.1)
        self.heat, self.drag = d.u(1.0, 1.6), d.u(0.25, 0.6)
        self.trim = d.sign() * d.u(0.08, 0.25)  # a little too light or too heavy
        self.warm, self.spin = d.u(0.2, 0.4), d.u(0.12, 0.25)
        self.prop = d.u(0.25, 0.45)

    def _launch(self):
        self.x, self.z, self.vz, self.lift, self.s = 0.0, 1.5, 0.0, 0.0, 0.0

    def _new_goal(self):
        self.gx = self._goals.u(-1.9, 1.9)
        self._until = self._clock + int(self._goals.u(7.0, 12.0) / DT)

    def _blow(self, z):
        return self.wind * math.tanh((z - self.calm) / self.depth)

    def _read(self):
        v = self._blow(self.z) + self.s
        return (self.z - 1.5) / 1.5, self.vz / 1.5, self.lift / 1.5, v / 1.5, (self.gx - self.x) / 2, self.s / 0.4, self.x / 3

    def _tick(self, u):
        lift, s = self.heat * _clip(u[0] + self.trim, -1.0, 1.0), self.prop * u[1]
        for _ in range(SUBSTEPS):
            self.lift += (lift - self.lift) * H / self.warm
            self.s += (s - self.s) * H / self.spin
            self.vz += (self.lift - self.drag * self.vz) * H
            self.z += self.vz * H
            if not 0.0 <= self.z <= self.TOP:
                self.z, self.vz = _clip(self.z, 0.0, self.TOP), 0.0
            self.x = _clip(self.x + (self._blow(self.z) + self.s) * H, -self.EDGE, self.EDGE)
        return 2 * math.exp(-abs(self.gx - self.x) / self.SCALE) - 1

    GAINS = (0.88, 1.59, 2.46, 2.15)

    def _law(self, dx, z, vz, lift, calm, wind, depth, heat, drag, trim, prop):
        kx, kz, kv, kb = self.GAINS
        speed = _clip(kx * dx, -1.6, 1.6)
        side = _clip(speed, -prop, prop)
        height = _clip(calm + depth * math.atanh(_clip((speed - side) / wind, -0.9, 0.9)), 0.1, 2.9)
        climb = _clip(kz * (height - z), -1.6, 1.6)
        force = drag * climb + kv * (climb - vz)
        return (force + kb * (force - lift)) / heat - trim, side / prop

    def _pilot(self, goal):
        dx = self.gx - self.x if goal else 0.0
        return self._law(dx, self.z, self.vz, self.lift, self.calm, self.wind, self.depth, self.heat, self.drag, self.trim, self.prop)


_BODIES = (_Jet, _Drifter)


def make(index, seed):
    if isinstance(index, bool) or index not in (0, 1):
        raise ValueError("Expected body 0 or 1")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected an integer seed of at least 0")
    return _BODIES[int(index)](int(index), int(seed))


# ---------------------------------------------------------------------------------------------------------------------------------
# Checks. Nothing above uses anything below.

GOLDEN = ("51faa290226e8f7c67eb0645418e5eb8a0fc76444c630fb4d351fdc288308f89", "c67e53d1e724776e239b8a3b18aa6cc13b0f6231340229cf1935b38b8e469361")


def _tape(index, seed, steps):
    d, rows = _Draw(index, seed, 9), []
    for t in range(steps):
        rows.append([d.u(-1.0, 1.0) if t % 3 else d.u(-0.3, 0.3) for _ in range(_BODIES[index].motors)])
    return rows


def _record(index, seed=CALIBRATION[-1], steps=400):
    body, rows = make(index, seed), []
    for a in _tape(index, seed, steps):
        r = body.step(a)
        rows.append(np.concatenate((body.observation, [r, body.crashes, body.active_ticks], body.expert(), body.expert(goal=False))))
    return np.array(rows)


def digest(index):
    import hashlib

    text = "\n".join(" ".join(f"{x:.7f}" for x in row) for row in _record(index) + 0.0)
    return hashlib.sha256(text.replace("-0.0000000", "0.0000000").encode()).hexdigest()


def visit(index, seed, kind, delay, steps=500):
    """One 20 s visit of a reference: zero, random (new every 40 ms), slow_random (held 0.4 s), safe or expert."""
    body, d = make(index, seed), _Draw(index, seed, 7)
    zero = np.zeros(body.motors)
    late, held, total = zero, zero, 0.0
    for t in range(steps):
        if kind in ("random", "slow_random") and (kind == "random" or t % 10 == 0):
            held = np.array([d.u(-1.0, 1.0) for _ in range(body.motors)])
        now = body.expert(goal=kind == "expert") if kind in ("safe", "expert") else held
        total += body.step(late if delay else now)
        late = now
    return total / steps, body.crashes, body.active_ticks, body.active_reward


KINDS = ("zero", "random", "slow_random", "safe", "expert")


def calibrate(seeds=None):
    seeds = list(CALIBRATION if seeds is None else seeds)
    for i in range(len(_BODIES)):
        rows = {(k, d): np.array([visit(i, s, k, d) for s in seeds]) for k in KINDS for d in (0, 40)}
        for (k, d), v in rows.items():
            gap = rows["expert", d][:, 0] - v[:, 0]
            print(f"body {i} {k:12s} {d:2d} ms  reward {v[:, 0].mean():+.4f}  failures {v[:, 1].mean():.3f}  per active minute "
                  f"{3000 * v[:, 1].sum() / v[:, 2].sum():.2f}  reward while active {v[:, 3].sum() / v[:, 2].sum():+.4f}  "
                  f"expert better on {int((gap > 0).sum())}/{len(seeds)}")


def test():
    for i, kind in enumerate(_BODIES):
        seeds = list(CALIBRATION)[:64]
        wires = set()
        for s in seeds:
            body, twin = make(i, s), make(i, s)
            n = len(body.observation)
            assert n == kind.SENSORS and body.motors == kind.motors and body.crashes == 0
            assert body.observation.dtype == np.float64 and body.observation.ndim == 1 and not body.observation.flags.writeable
            wires.add((tuple(body._order), tuple(body._sign), tuple(body._port), tuple(body._flip)))
            np.random.seed(s % 1000)  # the global state must not matter
            last = active = 0
            for t, a in enumerate(_tape(i, s, 150)):
                a = np.array(a) * (5.0 if t % 7 == 0 else 1.0)  # also far outside the range
                before = body.observation
                assert body.expert().shape == (body.motors,) and (abs(body.expert()) <= 1).all()
                body.expert(goal=False)
                np.testing.assert_array_equal(before, body.observation)  # asking the expert changes nothing
                r = body.step(a)
                np.random.random(3)
                q = 0.5 * (twin.step(np.clip(a, -1, 1), ticks=1) + twin.step(np.clip(a, -1, 1), ticks=1))
                assert r == q and -1.0 <= r <= 1.0
                np.testing.assert_array_equal(body.observation, twin.observation)
                assert np.isfinite(body.observation).all() and abs(body.observation).max() < 6
                assert body.crashes >= last and body.active_ticks - active in (0, 1, 2)
                last, active = body.crashes, body.active_ticks
            assert body.crashes == twin.crashes and body.active_ticks == twin.active_ticks
        assert len(wires) == len(seeds)
        for bad in ([0.0], [0.0] * (kind.motors + 1), [np.nan] * kind.motors, [[0.0] * kind.motors]):
            try:
                make(i, 1).step(bad)
            except ValueError:
                continue
            raise AssertionError("Accepted a wrong command")
        assert digest(i) == GOLDEN[i], "This file does not behave as it did when it was sealed"
    for bad in ((2, 1), (-1, 1), (True, 1), (0, -1), (0, 1.5), (0, True)):
        try:
            make(*bad)
        except ValueError:
            continue
        raise AssertionError("Accepted a wrong body or seed")
    print("All checks passed")


if __name__ == "__main__":
    import sys

    {"test": test, "calibrate": calibrate}[sys.argv[1]]()
