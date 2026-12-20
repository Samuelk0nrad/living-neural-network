"""Reinforcer2: the streaming actor-critic of `reinforcer`, plus a one-step body model.

Draft: ingredients are switchable so that each one can be measured on its own.
"""

from __future__ import annotations

import numpy as np

from ..api import Brain, Port
from ..plugs import Plugboard, Scaler, grown
from .reinforcer import ABS_MEAN, FEELING, Pool


class OneStep:
    """How the senses will change next tick: dz' = W m, with m = [1, z, dz, u, z*u].

    Fitted online by recursive least squares with forgetting, like the planner's
    forward model. Only its derivative with respect to the commands is used (the
    matrix B = d dz' / d u, which depends on the state through the z*u products):
    it carries the critic's judgement of the next state back to the commands.
    Columns are handed out when a channel first appears and never move.
    """

    def __init__(self, lam: float, p0: float):
        self.lam, self.p0 = lam, p0
        self.names: list[tuple] = []
        self.take = np.zeros(0, dtype=int)  # column -> position in the freshly built vector
        self.zslot = np.zeros(0, dtype=int)  # column -> sensor slot it needs (-1: none)
        self.uslot = np.zeros(0, dtype=int)  # column -> motor slot it needs (-1: none)
        self.W = np.zeros((0, 0))
        self.P = np.zeros((0, 0))
        self.noise = np.zeros(0)  # running squared error per output
        self.size = 0.0  # running mean square of dz per output, for the skill
        self.S = self.M = 0

    @staticmethod
    def fresh_names(S, M):
        return (
            [("1",)]
            + [("z", i) for i in range(S)]
            + [("d", i) for i in range(S)]
            + [("u", j) for j in range(M)]
            + [("zu", i, j) for i in range(S) for j in range(M)]
        )

    def resize(self, S, M):
        if (S, M) == (self.S, self.M):
            return
        self.S, self.M = S, M
        fresh = self.fresh_names(S, M)
        known = set(self.names)
        self.names += [n for n in fresh if n not in known]
        position = {n: i for i, n in enumerate(fresh)}
        self.take = np.array([position[n] for n in self.names], dtype=int)
        self.zslot = np.array([n[1] if n[0] in ("z", "d", "zu") else -1 for n in self.names], dtype=int)
        self.uslot = np.array([n[1] if n[0] == "u" else n[2] if n[0] == "zu" else -1 for n in self.names], dtype=int)
        F = len(self.names)
        old = self.P.shape[0]
        self.P = grown(self.P, (F, F))
        self.P[range(old, F), range(old, F)] = self.p0
        self.W = grown(self.W, (S, F))
        self.noise = grown(self.noise, (S,), 1.0)
        self.size = grown(np.atleast_1d(self.size), (S,), 1.0)

    def vector(self, z, d, u):
        fresh = np.concatenate([[1.0], z, d, u, np.outer(z, u).ravel()])
        return fresh[self.take]

    def columns(self, zmask, umask):
        ok = (self.zslot < 0) | zmask[np.maximum(self.zslot, 0)]
        ok &= (self.uslot < 0) | umask[np.maximum(self.uslot, 0)]
        return np.flatnonzero(ok)

    def update(self, m, y, cols, outs):
        whole = len(cols) == len(self.names)
        P = self.P if whole else self.P[np.ix_(cols, cols)]
        f = m[cols]
        Pf = P @ f
        gain = Pf / (self.lam + f @ Pf)
        W = self.W[outs][:, cols]
        error = y[outs] - W @ f
        bound = 4.0 * np.sqrt(self.noise[outs]) + 1e-6
        self.noise[outs] += 0.01 * (np.minimum(error**2, bound**2) - self.noise[outs])
        self.size[outs] += 0.01 * (np.minimum(y[outs] ** 2, 25.0) - self.size[outs])
        self.W[np.ix_(outs, cols)] = W + np.outer(np.clip(error, -bound, bound), gain)
        P = (P - np.outer(gain, Pf)) / self.lam
        cap = np.sqrt(np.minimum(1.0, self.p0 / np.maximum(np.diag(P), 1e-12)))
        P *= cap[:, None] * cap[None, :]
        P = 0.5 * (P + P.T)
        if whole:
            self.P = P
        else:
            self.P[np.ix_(cols, cols)] = P
        return error

    def jacobian(self, z, M):
        """B[i, j] = d dz'_i / d u_j at the senses z (only the u and z*u columns depend on u)."""
        D = np.zeros((len(self.names), M))
        cols = np.flatnonzero(self.uslot >= 0)
        zs = self.zslot[cols]
        D[cols, self.uslot[cols]] = np.where(zs < 0, 1.0, z[np.maximum(zs, 0)])
        return self.W @ D

    def skill(self, outs):
        if not len(outs):
            return 0.0
        return float(1 - self.noise[outs].sum() / max(self.size[outs].sum(), 1e-12))


class GradCritic:
    """A small critic whose slope is used: U(z) = theta . psi(z), with psi = [1, z, |z| - c, z_a z_b].

    Quadratic in the current senses, so its slope is linear in them: the shape of the
    value of a linear body with a quadratic cost. Fitted by least-squares TD(lambda)
    (Bradtke & Barto 1996, Boyan 2002): running sums A = sum e (psi - gamma psi')^T and
    b = sum e r with forgetting, solved with a small ridge every few ticks. Columns are
    appended when a sensor port first appears and never move; the sums of an unplugged
    port are kept, not forgotten.
    """

    def __init__(self, gamma, lam, forget, ridge, every=10):
        self.gamma, self.lam, self.forget, self.ridge, self.every = gamma, lam, forget, ridge, every
        self.kind = np.zeros(1, dtype=int)  # 0 bias, 1 z, 2 |z|, 3 product
        self.a = np.zeros(1, dtype=int)
        self.b = np.zeros(1, dtype=int)
        self.theta = np.zeros(1)
        self.A = np.zeros((1, 1))
        self.B = np.zeros(1)
        self.trace = np.zeros(1)
        self.last = None
        self.last_cols = None
        self.ticks = 0

    def add(self, kind, a, b):
        n = len(a)
        self.kind = np.concatenate([self.kind, np.full(n, kind)])
        self.a = np.concatenate([self.a, a])
        self.b = np.concatenate([self.b, b])
        F = len(self.kind)
        self.A = grown(self.A, (F, F))
        self.B = grown(self.B, (F,))
        self.theta = grown(self.theta, (F,))
        self.trace = grown(self.trace, (F,))
        self.last = None

    def features(self, z):
        zc = np.clip(z, -3, 3)
        psi = np.ones(len(self.kind))
        k = self.kind
        psi[k == 1] = zc[self.a[k == 1]]
        psi[k == 2] = np.abs(zc[self.a[k == 2]]) - ABS_MEAN
        psi[k == 3] = zc[self.a[k == 3]] * zc[self.b[k == 3]]
        return psi

    def columns(self, present):
        ok = (self.kind == 0) | (present[self.a] & present[self.b])
        return np.flatnonzero(ok)

    def update(self, z, reward, present):
        psi = self.features(z)
        cols = self.columns(present)
        whole = len(cols) == len(self.kind)
        if self.last is not None and np.array_equal(cols, self.last_cols):
            e = self.trace[cols]
            d = self.last[cols] - self.gamma * psi[cols]
            if whole:
                self.A *= self.forget
                self.A += np.outer(e, d)
            else:
                self.A[np.ix_(cols, cols)] = self.forget * self.A[np.ix_(cols, cols)] + np.outer(e, d)
            self.B[cols] = self.forget * self.B[cols] + e * reward
            self.ticks += 1
            if self.ticks % self.every == 0:
                A = self.A if whole else self.A[np.ix_(cols, cols)]
                n = (1 - self.forget**self.ticks) / (1 - self.forget)  # how much data the sums hold
                M = A.T @ A + (self.ridge * n) ** 2 * np.eye(len(cols))
                self.theta[cols] = np.linalg.solve(M, A.T @ self.B[cols])
        else:
            self.trace[:] = 0.0
        self.trace *= self.gamma * self.lam
        self.trace[cols] += psi[cols]
        self.last, self.last_cols = psi, cols

    def slope(self, z, present):
        """d U / d z."""
        zc = np.clip(z, -3, 3)
        inside = np.abs(z) < 3
        th, k, S = self.theta, self.kind, len(z)
        g = np.bincount(self.a[k == 1], th[k == 1], minlength=S)
        g += np.bincount(self.a[k == 2], th[k == 2] * np.sign(zc[self.a[k == 2]]), minlength=S)
        m = k == 3
        g += np.bincount(self.a[m], th[m] * zc[self.b[m]], minlength=S)
        g += np.bincount(self.b[m], th[m] * zc[self.a[m]], minlength=S)
        return g * inside * present


class Reinforcer2(Brain):
    def __init__(
        self,
        seed=0,
        gamma=0.99,
        lam=0.98,
        critic_rate=0.003,
        critic_kappa=2.0,
        actor_rate=0.003,
        actor_kappa=3.0,
        sigma=0.3,
        noise_tau=0.2,
        drift_tau=5.0,
        traces=(0.1, 1.0),
        cells_per_channel=128,
        min_cells=256,
        max_cells=1024,
        fan_in=4,
        sparsity=0.05,
        linear_gain=3.0,
        cell_gain=1.0,
        feel=True,
        groups=True,  # every group of features learns at the same speed in function space
        quad=True,  # products of pairs of senses as features
        quad_budget=256,  # at most this many products per port
        model=True,  # one-step model of the senses; its gradient trains the actor
        model_lam=0.999,
        svg_rate=0.003,  # step size of the model-based actor update
        pg=True,  # keep the trial-and-error actor update
        direct=False,  # also follow the critic's own weight on the last command (measured: wrong sign)
        slope_critic=True,  # take the slope from a small quadratic RLS-TD critic, not from the main critic
        slope_forget=0.9995,
        slope_ridge=0.01,
        svg_norm=True,  # divide the model-based gradient by its running size (per motor)
    ):
        super().__init__(seed)
        self.gamma, self.lam = gamma, lam
        self.critic_rate, self.critic_kappa = critic_rate, critic_kappa
        self.actor_rate, self.actor_kappa = actor_rate, actor_kappa
        self.sigma, self.noise_tau, self.drift_tau = sigma, noise_tau, drift_tau
        self.trace_taus = tuple(traces)
        self.cells_per_channel, self.min_cells, self.max_cells = cells_per_channel, min_cells, max_cells
        self.fan_in, self.sparsity = fan_in, sparsity
        self.linear_gain, self.cell_gain = linear_gain, cell_gain
        self.feel = feel
        self.use_groups, self.use_quad, self.quad_budget = groups, quad, quad_budget
        self.use_model, self.svg_rate, self.use_pg = model, svg_rate, pg
        self.direct = direct
        self.use_slope = slope_critic
        self.svg_norm = svg_norm
        self.slope = GradCritic(gamma, lam, slope_forget, slope_ridge)

        self.board = Plugboard()
        self.scaler = Scaler()
        self.change_scaler = Scaler()
        self.pending: list[Port] = []

        self.n_inputs = 0
        kinds = 2 + len(self.trace_taus)
        self.sensor_inputs = np.zeros((kinds, 0), dtype=int)
        self.motor_inputs = np.zeros(0, dtype=int)
        self.input_port: list[str] = []

        # Features: bias, plain features of the inputs, cells, products of senses.
        self.n_features = 1
        self.group = np.zeros(1, dtype=int)  # feature -> group: 0 plain (with bias), 1 cells, 2 products
        self.linear_value = np.zeros(0, dtype=int)
        self.linear_abs = np.zeros(0, dtype=int)
        self.pools: dict[str, Pool] = {}
        self.pair_a = np.zeros(0, dtype=int)  # products: sensor slots of the two factors
        self.pair_b = np.zeros(0, dtype=int)
        self.pair_feature = np.zeros(0, dtype=int)
        self.group_size = np.ones(3)  # running mean of the squared norm of each group

        self.value = np.zeros(1)
        self.value_trace = np.zeros(1)
        self.policy = np.zeros((0, 1))
        self.policy_trace = np.zeros((0, 1))

        self.model = OneStep(model_lam, 10.0)
        self.z = np.zeros(0)
        self.dz = np.zeros(0)
        self.slow = np.zeros((len(self.trace_taus), 0))
        self.command = np.zeros(0)
        self.noise = np.zeros(0)
        self.drift = np.zeros(0)
        self.features = None
        self.prev = None  # what the model-based update needs from the last tick
        self.return_trace = 0.0
        self.return_mean, self.return_var, self.return_count = 0.0, 1.0, 0
        self.grad_ms = np.zeros(0)
        self.log = {"delta": 0.0, "value": 0.0, "step": 0.0, "actor_step": 0.0, "grad": 0.0, "svg": 0.0}
        if feel:
            self.attach(Port(FEELING, "sensor", 1))

    # ---------------------------------------------------------------- ports

    def attach(self, port):
        if self.board.attach(port):
            self.pending.append(port)

    def detach(self, name):
        self.board.detach(name)
        port = self.board.ports[name]
        if port.kind == "actuator":
            self.policy_trace[self.board.slots[name]] = 0.0

    def _grow_features(self, n, group):
        start = self.n_features
        self.n_features += n
        F = self.n_features
        self.group = np.concatenate([self.group, np.full(n, group, dtype=int)])
        self.value, self.value_trace = grown(self.value, (F,)), grown(self.value_trace, (F,))
        M = self.board.motor_size
        self.policy, self.policy_trace = grown(self.policy, (M, F)), grown(self.policy_trace, (M, F))
        if self.features is not None:
            self.features = grown(self.features, (F,))
        return start

    def _add_inputs(self, port, n):
        positions = np.arange(self.n_inputs, self.n_inputs + n)
        self.n_inputs += n
        self.input_port += [port.name] * n
        self.linear_value = np.append(self.linear_value, self._grow_features(n, 0) + np.arange(n))
        self.linear_abs = np.append(self.linear_abs, self._grow_features(n, 0) + np.arange(n))
        return positions

    def _build_pending(self):
        if not self.pending:
            return
        self.prev = None  # last tick's model inputs no longer fit the grown model
        S, M = self.board.sensor_size, self.board.motor_size
        kinds = self.sensor_inputs.shape[0]
        self.sensor_inputs = grown(self.sensor_inputs, (kinds, S))
        self.motor_inputs = grown(self.motor_inputs, (M,))
        self.z, self.dz = grown(self.z, (S,)), grown(self.dz, (S,))
        self.slow = grown(self.slow, (len(self.trace_taus), S))
        self.command, self.noise, self.drift = grown(self.command, (M,)), grown(self.noise, (M,)), grown(self.drift, (M,))
        self.grad_ms = grown(self.grad_ms, (M,))
        self.policy, self.policy_trace = grown(self.policy, (M, self.n_features)), grown(self.policy_trace, (M, self.n_features))
        self.model.resize(S, M)
        for port in self.pending:
            slots = self.board.slots[port.name]
            if port.kind == "sensor":
                for kind in range(kinds):
                    self.sensor_inputs[kind, slots] = self._add_inputs(port, port.size)
            else:
                self.motor_inputs[slots] = self._add_inputs(port, port.size)
        live = np.array([name in self.board.active for name in self.input_port])
        for port in self.pending:
            if port.kind != "sensor":
                continue
            own = np.array([i for i, name in enumerate(self.input_port) if name == port.name])
            others = np.flatnonzero(live & (np.array(self.input_port) != port.name))
            cells = int(np.clip(self.cells_per_channel * port.size, self.min_cells, self.max_cells))
            if cells:
                active = max(1, round(self.sparsity * cells))
                start = self._grow_features(cells, 1)
                self.pools[port.name] = Pool(port.name, start, own, others, self.rng, cells, self.fan_in, active)
            if self.use_quad:
                self._add_pairs(port)
            if self.use_slope:
                self._add_slope_columns(port)
        self.pending = []

    def _add_slope_columns(self, port):
        mine = np.arange(self.board.sensor_size)[self.board.slots[port.name]]
        live = np.flatnonzero(self.board.mask("sensor"))
        older = np.setdiff1d(live, mine)
        pairs = [(a, b) for k, a in enumerate(mine) for b in mine[k:]] + [(a, b) for a in mine for b in older]
        if len(pairs) > self.quad_budget:
            pick = self.rng.choice(len(pairs), self.quad_budget, replace=False)
            pairs = [pairs[i] for i in np.sort(pick)]
        self.slope.add(1, mine, mine)
        self.slope.add(2, mine, mine)
        if pairs:
            a, b = np.array(pairs).T
            self.slope.add(3, a, b)

    def _add_pairs(self, port):
        """Products of the new port's senses with each other and with every live sense."""
        mine = np.arange(self.board.sensor_size)[self.board.slots[port.name]]
        live = np.flatnonzero(self.board.mask("sensor"))
        older = np.setdiff1d(live, mine)
        pairs = [(a, b) for k, a in enumerate(mine) for b in mine[k:]] + [(a, b) for a in mine for b in older]
        if len(pairs) > self.quad_budget:
            pick = self.rng.choice(len(pairs), self.quad_budget, replace=False)
            pairs = [pairs[i] for i in np.sort(pick)]
        if not pairs:
            return
        start = self._grow_features(len(pairs), 2)
        a, b = np.array(pairs).T
        self.pair_a = np.append(self.pair_a, a)
        self.pair_b = np.append(self.pair_b, b)
        self.pair_feature = np.append(self.pair_feature, start + np.arange(len(pairs)))

    # ---------------------------------------------------------------- features

    def _features(self, senses, dt):
        board = self.board
        present = board.mask("sensor")
        x = board.read(senses)
        z = np.clip(self.scaler(x, present), -5, 5) * present
        change = np.clip(self.change_scaler(z - self.z, present), -5, 5) * present
        self.dz = (z - self.z) * present
        self.z = z
        for i, tau in enumerate(self.trace_taus):
            self.slow[i] += (z - self.slow[i]) * min(1.0, dt / tau)
            self.slow[i] *= present

        inputs = np.zeros(self.n_inputs)
        inputs[self.sensor_inputs[0]] = z
        inputs[self.sensor_inputs[1]] = change
        for i in range(len(self.trace_taus)):
            inputs[self.sensor_inputs[2 + i]] = self.slow[i]
        motors = board.mask("actuator")
        live = np.zeros(self.n_inputs, dtype=bool)
        live[self.sensor_inputs[:, present].ravel()] = True
        inputs[self.motor_inputs] = self.command * motors
        live[self.motor_inputs[motors]] = True

        phi = np.zeros(self.n_features)
        phi[0] = 1.0
        n_live = max(int(live.sum()), 1)
        gain = self.linear_gain / np.sqrt(n_live * 2)
        phi[self.linear_value] = gain * inputs
        phi[self.linear_abs] = gain * (np.abs(inputs) - ABS_MEAN) * live
        pools = [p for p in self.pools.values() if p.name in board.active]
        if pools:
            scale = self.cell_gain / np.sqrt(sum(p.active for p in pools))
            for pool in pools:
                phi[pool.winners(inputs)] = scale
        q = 0.0
        if len(self.pair_a):
            on = present[self.pair_a] & present[self.pair_b]
            n_on = int(on.sum())
            if n_on:
                q = 1.0 / np.sqrt(n_on)
                zc = np.clip(z, -3, 3)
                phi[self.pair_feature] = q * zc[self.pair_a] * zc[self.pair_b] * on
        self.cache = {"inputs": inputs, "live": live, "gain": gain, "q": q, "present": present}
        return phi

    def _value_gradient(self):
        """d V / d (this tick's senses) and d V / d (last tick's command), from the cached features."""
        c = self.cache
        w = self.value
        g_in = c["gain"] * (w[self.linear_value] + w[self.linear_abs] * np.sign(c["inputs"]) * c["live"])
        rates = [min(1.0, 0.02 / tau) for tau in self.trace_taus]
        S = self.board.sensor_size
        g_z = g_in[self.sensor_inputs[0]].copy()
        g_z += g_in[self.sensor_inputs[1]] / np.sqrt(self.change_scaler.var[:S] + 1e-4)
        for i, r in enumerate(rates):
            g_z += r * g_in[self.sensor_inputs[2 + i]]
        if c["q"] and len(self.pair_a):
            zc = np.clip(self.z, -3, 3)
            wp = w[self.pair_feature] * c["q"]
            g_z += np.bincount(self.pair_a, wp * zc[self.pair_b], minlength=S)
            g_z += np.bincount(self.pair_b, wp * zc[self.pair_a], minlength=S)
        g_z *= c["present"]
        g_u = g_in[self.motor_inputs]
        return g_z, g_u

    # ---------------------------------------------------------------- learning

    def _scaled(self, valence):
        self.return_trace = self.gamma * self.return_trace + valence
        self.return_count += 1
        rate = max(1e-4, 1.0 / self.return_count)
        delta = self.return_trace - self.return_mean
        self.return_mean += rate * delta
        self.return_var += rate * (delta * (self.return_trace - self.return_mean) - self.return_var)
        self.return_scale = max(np.sqrt(self.return_var), 1.0)
        return valence / self.return_scale

    @staticmethod
    def _bounded(rate, kappa, delta, trace):
        size = rate * kappa * max(abs(delta), 1.0) * np.abs(trace).sum()
        return rate / max(size, 1.0)

    def _group_scale(self, phi):
        """Per feature: how much faster than the plain features it should learn."""
        if not self.use_groups:
            return None
        norms = np.bincount(self.group, phi**2, minlength=3)
        seen = norms > 0
        self.group_size[seen] += 0.001 * (norms[seen] - self.group_size[seen])
        ratio = self.group_size[0] / np.maximum(self.group_size, 1e-6)
        return ratio[self.group]

    def step(self, senses, valence, dt):
        self._build_pending()
        if self.feel:
            senses = {**senses, FEELING: np.array([valence])}
        phi = self._features(senses, dt)
        reward = self._scaled(valence)
        motors = self.board.mask("actuator")
        present = self.cache["present"]
        scale = self._group_scale(phi)

        if self.features is not None:
            delta = reward + self.gamma * (self.value @ phi) - self.value @ self.features
            e = self.value_trace if scale is None else self.value_trace * scale
            step = self._bounded(self.critic_rate, self.critic_kappa, delta, e)
            self.value += step * delta * e
            self.log.update(delta=delta, step=step)
            if self.use_pg:
                E = self.policy_trace if scale is None else self.policy_trace * scale
                actor_step = self._bounded(self.actor_rate, self.actor_kappa, delta, E)
                self.policy += actor_step * delta * E
                self.log["actor_step"] = actor_step

        if self.use_slope:
            self.slope.update(self.z, reward, present)

        if self.use_model and self.prev is not None:
            m, prev_phi, prev_mean, prev_free, prev_z = self.prev
            outs = np.flatnonzero(present)
            cols = self.model.columns(present, motors)
            self.model.update(m, self.dz, cols, outs)
            self._svg(prev_phi, prev_mean, prev_free, prev_z, motors)

        mean = np.tanh(self.policy @ phi)
        jitter, expected = self._jitter(dt)
        raw = mean + self.sigma * jitter
        command = np.clip(raw, -1, 1) * motors
        surprise = (command - np.clip(mean + self.sigma * expected, -1, 1)) / self.sigma * motors

        fade = self.gamma * self.lam
        self.value_trace = fade * self.value_trace + phi
        if self.use_pg:
            self.policy_trace = fade * self.policy_trace + np.outer(surprise, phi)
        if self.use_model:
            m = self.model.vector(self.z, self.dz, command)
            free = (np.abs(raw) < 1) & motors  # commands that were not clipped
            self.prev = (m, phi, mean, free, self.z.copy())
        self.features = phi
        self.command = command
        self.log["value"] = float(self.value @ phi)
        return self.board.write(command)

    def _svg(self, prev_phi, prev_mean, free, prev_z, motors):
        """Move last tick's choice along d [reward + gamma V(now)] / d command, through the model."""
        if self.use_slope:
            g_z, g_cmd = self.slope.slope(self.z, self.cache["present"]), 0.0
        else:
            g_z, g_cmd = self._value_gradient()
        g_z = self.gamma * g_z
        if self.feel:  # the reward of this tick is the felt valence, one of the senses
            slot = self.board.slots[FEELING].start
            g_z[slot] += np.sqrt(self.scaler.var[slot] + 1e-4) / self.return_scale
        B = self.model.jacobian(prev_z, self.board.motor_size)
        g_u = B.T @ g_z + (self.gamma * g_cmd if self.direct else 0.0)
        g_u *= motors
        self.grad_ms += 0.001 * (g_u**2 - self.grad_ms)
        self.log["grad"] = float(np.sqrt(self.grad_ms[motors].mean())) if motors.any() else 0.0
        if self.svg_norm:
            g_u = np.clip(g_u / np.sqrt(self.grad_ms + 1e-12), -3, 3)
        push = g_u * free * (1 - prev_mean**2)
        if not np.any(push):
            return
        x = prev_phi if self.features is None else prev_phi
        scale = self._last_scale(x)
        # Bound: the step may move the choice at the last state by at most 0.01 per tick.
        change = self.svg_rate * np.abs(push) * float((scale * x * x).sum())
        shrink = np.minimum(1.0, 0.01 / np.maximum(change, 1e-12))
        self.policy += self.svg_rate * np.outer(push * shrink, scale * x)
        self.log["svg"] = float(np.mean(shrink))

    def _last_scale(self, phi):
        if not self.use_groups:
            return np.ones_like(phi)
        ratio = self.group_size[0] / np.maximum(self.group_size, 1e-6)
        return ratio[self.group]

    def _jitter(self, dt):
        decay = min(1.0, dt / self.noise_tau)
        expected = (1 - decay) * self.noise
        self.noise = expected + np.sqrt(2 * decay) * self.rng.standard_normal(len(self.noise))
        if self.drift_tau <= 0:
            return self.noise, expected
        slow = min(1.0, dt / self.drift_tau)
        gain = np.sqrt((self.noise_tau + self.drift_tau) / self.drift_tau)
        expected = gain * (1 - slow) * (expected - self.drift)
        self.drift += (self.noise - self.drift) * slow
        return gain * (self.noise - self.drift), expected

    def stats(self):
        groups = np.bincount(self.group, np.abs(self.value), minlength=3)
        actor = np.bincount(self.group, np.abs(self.policy).sum(axis=0), minlength=3) if self.policy.size else np.zeros(3)
        outs = np.flatnonzero(self.board.mask("sensor"))
        return {
            "features": self.n_features,
            "value": self.log["value"],
            "critic_plain": groups[0],
            "critic_cells": groups[1],
            "critic_pairs": groups[2],
            "actor_plain": actor[0],
            "actor_cells": actor[1],
            "actor_pairs": actor[2],
            "model_skill": self.model.skill(outs),
            "grad": self.log["grad"],
            "svg_shrink": self.log["svg"],
        }


BRAIN = Reinforcer2
