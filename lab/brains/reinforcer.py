"""Reinforcer: a streaming actor-critic on a sparse random expansion.

The brain keeps no model of its body. It learns two things from valence alone, one tick
at a time, for its whole life:

- a critic, which guesses how good the near future will feel from the current features,
- an actor, which turns the same features into motor commands.

Each command is the actor's choice plus a slowly wandering exploration noise. Whenever
the critic is pleasantly or unpleasantly surprised (the TD error, the "dopamine" signal),
the actor moves its choice towards or away from the noise it recently made, in the
situations in which it made it (an eligibility trace: pre x post x dopamine).

The features are the normalised senses, their changes, two slow traces of them, the
previous commands, and a fixed sparse random expansion of all that, as in the mushroom
body of a fly: many cells, each looking at a few inputs, of which only the most excited
few percent fire.

Two details decide whether anything is learned at all (see research/branches/2-reinforcer.md):

- The actor credits only the *fresh* part of the smooth noise (its innovation). The
  noise of this tick is mostly left over from earlier ticks, and that earlier noise also
  put the body where it is now; crediting it biases learning, on tracker to the wrong sign.
- Valence itself is one of the inputs. The critic then only has to predict how the
  feeling will change, and the TD error becomes roughly "change of valence", which is far
  less noisy than what a critic can predict from the senses alone.

Sources: Doya 2000 (continuous-time actor-critic with filtered exploration noise),
Fremaux, Sprekeler & Gerstner 2013 (the same with three-factor rules), Elsayed, Vasan &
Mahmood 2024 (streaming RL: overshoot-bounded steps, reward scaling), Litwin-Kumar et al.
2017 and Shen, Dasgupta & Navlakha 2023 (sparse random expansions).
"""

from __future__ import annotations

import numpy as np

from ..api import Brain, Port
from ..plugs import Plugboard, Scaler, grown

FEELING = "valence (inner sense)"  # cannot collide with a body's port names
ABS_MEAN = np.sqrt(2 / np.pi)  # mean of |z| for a standard normal z: centres the rectified features


class Pool:
    """Fixed random cells that belong to one sensor port.

    Every cell sums a few randomly chosen inputs with random weights. At least one of
    them comes from the pool's own port, the rest from anything plugged in when the pool
    was made. Only the `active` most excited cells of the pool fire (value 1), the rest
    are silent. A pool never changes after it is made, so what the brain learned about
    its cells stays valid when other ports come and go.
    """

    def __init__(self, name, start, own, others, rng, cells, fan_in, active):
        self.name = name
        self.start = start  # index of the first cell in the feature vector
        self.size = cells
        self.active = active
        choices = np.concatenate([own, others]) if len(others) else own
        self.inputs = rng.choice(choices, (cells, fan_in))
        self.inputs[:, 0] = rng.choice(own, cells)  # every cell hears its own port
        self.weights = rng.standard_normal((cells, fan_in)) / np.sqrt(fan_in)
        self.bias = 0.5 * rng.standard_normal(cells)  # cells differ in how easily they fire

    def winners(self, inputs):
        drive = (inputs[self.inputs] * self.weights).sum(axis=1) + self.bias
        return self.start + np.argpartition(-drive, self.active)[: self.active]


class Reinforcer(Brain):
    def __init__(
        self,
        seed=0,
        gamma=0.99,  # discount per tick: a horizon of about 2 s at 50 ticks per second
        lam=0.98,  # eligibility trace decay (TD(lambda)): credit reaches back about 1 s
        critic_rate=0.003,  # step size of the critic, before the overshoot bound
        critic_kappa=2.0,  # overshoot bound of the critic (Elsayed et al. 2024)
        actor_rate=0.003,
        actor_kappa=3.0,
        sigma=0.3,  # exploration noise, in command units
        noise_tau=0.2,  # seconds: exploration noise is smooth so that bodies with inertia feel it
        drift_tau=5.0,  # seconds; if > 0 the noise loses its slow part, so the body does not wander off
        traces=(0.1, 1.0),  # seconds: slow copies of the senses, a little memory
        cells_per_channel=128,  # expansion cells per sensor channel ...
        min_cells=256,  # ... with at least this many ...
        max_cells=1024,  # ... and at most this many per port
        fan_in=4,
        sparsity=0.05,  # fraction of a pool's cells that fire
        linear_gain=3.0,  # weight of the plain features relative to the cells (1.0 and 6.0 both fail on tracker)
        cell_gain=1.0,
        use_abs=True,  # add |z| next to z: lets linear readouts see distances
        use_command=True,  # previous commands as features
        center=True,  # subtract the running mean of each sense (False: only divide by its size)
        credit="innovation",  # which noise the actor credits: "innovation" (fresh part) or "total"
        feel=True,  # valence is also an input: the critic then only has to predict its changes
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
        self.use_abs = use_abs
        self.use_command = use_command
        self.center = center
        self.credit = credit
        self.feel = feel

        self.board = Plugboard()
        self.scaler = Scaler()  # senses
        self.change_scaler = Scaler()  # their changes from tick to tick
        self.pending: list[Port] = []  # ports seen for the first time, waiting for their cells

        # The input vector: for every sensor channel its value, change and traces, for
        # every motor channel its previous command. Positions are handed out on arrival
        # and never move.
        self.n_inputs = 0
        kinds = 2 + len(self.trace_taus)
        self.sensor_inputs = np.zeros((kinds, 0), dtype=int)  # [kind, sensor slot] -> input position
        self.motor_inputs = np.zeros(0, dtype=int)  # [motor slot] -> input position
        self.input_port: list[str] = []  # which port every input position belongs to

        # The feature vector: bias, then for every input its plain features, then cells.
        self.n_features = 1
        self.linear_value = np.zeros(0, dtype=int)  # [input position] -> feature index of z
        self.linear_abs = np.zeros(0, dtype=int)  # [input position] -> feature index of |z|
        self.pools: dict[str, Pool] = {}

        # Learned weights and their eligibility traces.
        self.value = np.zeros(1)  # critic
        self.value_trace = np.zeros(1)
        self.policy = np.zeros((0, 1))  # actor: one row per motor channel
        self.policy_trace = np.zeros((0, 1))

        # State that lives from tick to tick.
        self.z = np.zeros(0)
        self.slow = np.zeros((len(self.trace_taus), 0))
        self.command = np.zeros(0)  # what was sent last tick
        self.noise = np.zeros(0)  # exploration, per motor channel
        self.drift = np.zeros(0)  # the slow part of the noise, taken out again if drift_tau > 0
        self.features = None  # features of the previous tick
        self.return_trace = 0.0  # discounted sum of valence, for reward scaling
        self.return_mean, self.return_var, self.return_count = 0.0, 1.0, 0
        self.log = {"delta": 0.0, "value": 0.0, "step": 0.0, "actor_step": 0.0}
        if feel:  # an inner sensor that carries the valence of the moment
            self.attach(Port(FEELING, "sensor", 1))

    # ---------------------------------------------------------------- ports

    def attach(self, port):
        if self.board.attach(port):
            self.pending.append(port)

    def detach(self, name):
        self.board.detach(name)
        port = self.board.ports[name]
        if port.kind == "actuator":  # forget which noise it made: it can no longer be credited
            self.policy_trace[self.board.slots[name]] = 0.0

    def _grow_features(self, n):
        start = self.n_features
        self.n_features += n
        F = self.n_features
        self.value, self.value_trace = grown(self.value, (F,)), grown(self.value_trace, (F,))
        M = self.board.motor_size
        self.policy, self.policy_trace = grown(self.policy, (M, F)), grown(self.policy_trace, (M, F))
        if self.features is not None:  # the new features were silent last tick
            self.features = grown(self.features, (F,))
        return start

    def _add_inputs(self, port, n):
        positions = np.arange(self.n_inputs, self.n_inputs + n)
        self.n_inputs += n
        self.input_port += [port.name] * n
        self.linear_value = np.append(self.linear_value, self._grow_features(n) + np.arange(n))
        abs_start = self._grow_features(n) if self.use_abs else 0
        self.linear_abs = np.append(self.linear_abs, abs_start + np.arange(n))
        return positions

    def _build_pending(self):
        """Give every newly seen port its inputs, features and (for sensors) its cells."""
        if not self.pending:
            return
        S, M = self.board.sensor_size, self.board.motor_size
        kinds = self.sensor_inputs.shape[0]
        self.sensor_inputs = grown(self.sensor_inputs, (kinds, S))
        self.motor_inputs = grown(self.motor_inputs, (M,))
        self.z, self.slow = grown(self.z, (S,)), grown(self.slow, (len(self.trace_taus), S))
        self.command, self.noise, self.drift = grown(self.command, (M,)), grown(self.noise, (M,)), grown(self.drift, (M,))
        self.policy, self.policy_trace = grown(self.policy, (M, self.n_features)), grown(self.policy_trace, (M, self.n_features))
        for port in self.pending:
            slots = self.board.slots[port.name]
            if port.kind == "sensor":
                for kind in range(kinds):
                    self.sensor_inputs[kind, slots] = self._add_inputs(port, port.size)
            else:
                self.motor_inputs[slots] = self._add_inputs(port, port.size)
        # Cells come after all inputs exist, so pools made together can see each other.
        live = np.array([name in self.board.active for name in self.input_port])
        for port in self.pending:
            if port.kind != "sensor":
                continue
            own = np.array([i for i, name in enumerate(self.input_port) if name == port.name])
            others = np.flatnonzero(live & (np.array(self.input_port) != port.name))
            cells = int(np.clip(self.cells_per_channel * port.size, self.min_cells, self.max_cells))
            if cells == 0:
                continue
            active = max(1, round(self.sparsity * cells))
            start = self._grow_features(cells)
            self.pools[port.name] = Pool(port.name, start, own, others, self.rng, cells, self.fan_in, active)
        self.pending = []

    # ---------------------------------------------------------------- features

    def _features(self, senses, dt):
        board = self.board
        present = board.mask("sensor")
        x = board.read(senses)
        z = self.scaler(x, present)
        if not self.center:  # keep the sensor's own zero: often it means "no error"
            z = x / np.sqrt(self.scaler.var + self.scaler.mean**2 + 1e-4)
        z = np.clip(z, -5, 5) * present
        change = np.clip(self.change_scaler(z - self.z, present), -5, 5) * present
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
        if self.use_command:
            inputs[self.motor_inputs] = self.command * motors
            live[self.motor_inputs[motors]] = True

        phi = np.zeros(self.n_features)
        phi[0] = 1.0
        n_live = max(int(live.sum()), 1)
        gain = self.linear_gain / np.sqrt(n_live * (2 if self.use_abs else 1))
        phi[self.linear_value] = gain * inputs
        if self.use_abs:
            phi[self.linear_abs] = gain * (np.abs(inputs) - ABS_MEAN) * live
        pools = [p for p in self.pools.values() if p.name in board.active]
        if pools:
            scale = self.cell_gain / np.sqrt(sum(p.active for p in pools))
            for pool in pools:
                phi[pool.winners(inputs)] = scale
        return phi

    # ---------------------------------------------------------------- learning

    def _scaled(self, valence):
        """Valence divided by the spread of the discounted return (Elsayed et al. 2024)."""
        self.return_trace = self.gamma * self.return_trace + valence
        self.return_count += 1
        rate = max(1e-4, 1.0 / self.return_count)
        delta = self.return_trace - self.return_mean
        self.return_mean += rate * delta
        self.return_var += rate * (delta * (self.return_trace - self.return_mean) - self.return_var)
        # Floor of 1: a life that has felt nothing yet (var = 0) must not blow up the first bite.
        return valence / max(np.sqrt(self.return_var), 1.0)

    @staticmethod
    def _bounded(rate, kappa, delta, trace):
        """Overshoot-bounded step size: one update can undo at most 1/kappa of the error."""
        size = rate * kappa * max(abs(delta), 1.0) * np.abs(trace).sum()
        return rate / max(size, 1.0)

    def step(self, senses, valence, dt):
        self._build_pending()
        if self.feel:
            senses = {**senses, FEELING: np.array([valence])}
        phi = self._features(senses, dt)
        reward = self._scaled(valence)
        motors = self.board.mask("actuator")

        if self.features is not None:
            delta = reward + self.gamma * (self.value @ phi) - self.value @ self.features
            step = self._bounded(self.critic_rate, self.critic_kappa, delta, self.value_trace)
            self.value += step * delta * self.value_trace
            actor_step = self._bounded(self.actor_rate, self.actor_kappa, delta, self.policy_trace)
            self.policy += actor_step * delta * self.policy_trace
            self.log.update(delta=delta, step=step, actor_step=actor_step)

        # Act: the actor's choice plus smooth noise (an Ornstein-Uhlenbeck process).
        mean = np.tanh(self.policy @ phi)
        jitter, expected = self._jitter(dt)
        command = np.clip(mean + self.sigma * jitter, -1, 1) * motors
        if self.credit == "innovation":
            # Credit only the fresh part of the noise. The rest was decided by earlier
            # noise, which also put the body where it is now, so it is correlated with the
            # situation and would bias the learning (measured: the wrong sign on tracker).
            surprise = (command - np.clip(mean + self.sigma * expected, -1, 1)) / self.sigma * motors
        else:
            surprise = (command - mean) / self.sigma * motors

        # Eligibility: which features were active, and which noise went with them.
        fade = self.gamma * self.lam
        self.value_trace = fade * self.value_trace + phi
        self.policy_trace = fade * self.policy_trace + np.outer(surprise, phi)
        self.features = phi
        self.command = command
        self.log["value"] = float(self.value @ phi)
        return self.board.write(command)

    def _jitter(self, dt):
        """Next exploration noise per motor, and the part of it that was already predictable."""
        decay = min(1.0, dt / self.noise_tau)
        expected = (1 - decay) * self.noise
        self.noise = expected + np.sqrt(2 * decay) * self.rng.standard_normal(len(self.noise))
        if self.drift_tau <= 0:
            return self.noise, expected
        # Band-pass: subtract a slow average so the body does not wander off; unit variance.
        slow = min(1.0, dt / self.drift_tau)
        gain = np.sqrt((self.noise_tau + self.drift_tau) / self.drift_tau)
        expected = gain * (1 - slow) * (expected - self.drift)
        self.drift += (self.noise - self.drift) * slow
        return gain * (self.noise - self.drift), expected

    def stats(self):
        return {
            "features": self.n_features,
            "value": self.log["value"],
            "delta": self.log["delta"],
            "critic_step": self.log["step"],
            "actor_step": self.log["actor_step"],
            "policy_norm": float(np.abs(self.policy).sum()),
        }


BRAIN = Reinforcer
