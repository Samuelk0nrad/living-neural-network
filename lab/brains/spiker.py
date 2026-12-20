"""Spiker: the owner's living spiking network as the core of a brain that learns to act.

The picture (Maass et al. 2002, "liquid state machine"; Fremaux, Sprekeler & Gerstner
2013, spiking actor-critic):

    senses --(ON/OFF currents)--> spiking core (network.py, plasticity on)
           --(spike traces)--> critic: how good is the near future?   -> TD error = "dopamine"
                           `-> actor:  motor commands + exploration    -> learns from dopamine

The core is never trained for the task. It keeps its own STDP and homeostasis, so it
is a living, slowly drifting fading memory of what the senses did. Only the readouts
learn, with a three-factor rule: change = dopamine x eligibility, where the
eligibility remembers which presynaptic activity went together with which wiggle of
the motor output.

Two switches answer "what does the living core add, and what does it cost?":
    core=False     no spiking network; the readouts see the sense channels directly
    plastic=False  the spiking core runs, but its internal learning is frozen
"""

from __future__ import annotations

import numpy as np

from network import Config, Network

from ..api import Brain, Port
from ..plugs import Plugboard, Scaler, grown


class Spiker(Brain):
    def __init__(
        self,
        seed=0,
        core=True,  # False: readouts learn straight from the sense channels
        plastic=True,  # False: freeze STDP, inhibitory STDP and homeostasis in the core
        neurons=500,
        fan_in=20,  # excitatory neurons that each input channel feeds
        gain=1.0,  # nA of input current per unit of channel activity
        trace_ms=50.0,  # time constant of the spike traces the readouts see
        gamma=0.98,  # discount per tick: the critic looks about 1 s ahead
        lam_critic=0.8,  # how long the critic's eligibility lasts (fraction of gamma per tick)
        lam_actor=0.98,  # the actor's: a wiggle shows in the valence only after ~0.5 s
        critic_rate=0.1,
        r_bar_s=30.0,  # seconds over which the usual valence is averaged
        actor_rate=0.003,
        forget_s=100.0,  # actor weights decay with this time constant (s)
        sigma=0.6,  # exploration: size of the motor noise
        noise_s=0.3,  # exploration: how long one wiggle lasts (s)
    ):
        super().__init__(seed)
        self.use_core = core
        self.fan_in, self.gain = fan_in, gain
        self.gamma, self.lam_critic, self.lam_actor = gamma, lam_critic, lam_actor
        self.critic_rate, self.actor_rate = critic_rate, actor_rate
        self.sigma, self.noise_s, self.forget_s = sigma, noise_s, forget_s

        self.board = Plugboard()
        self.sense_scale = Scaler()  # raw senses -> mean 0, spread 1
        self.change_scale = Scaler()  # tick-to-tick changes of the ON/OFF channels
        self.feature_scale = Scaler()  # whatever the readouts see -> mean 0, spread 1
        self.last_on_off = np.zeros((0, 2))

        if core:
            config = Config(N=neurons, dt=1.0, delay_steps=2)
            if not plastic:
                config.plastic, config.eta, config.eta_s = False, 0.0, 0.0
            # The network draws its own random numbers; seeding it from self.rng keeps rule 4.
            self.net = Network(config, seed=int(self.rng.integers(2**31)))
            self.excitatory = np.flatnonzero(~self.net.inhibitory)
            self.substeps = 20  # 1-ms network steps per 20-ms bench tick
            self.decay = np.exp(-config.dt / trace_ms)
            self.trace = np.zeros(neurons)
            self.projection = np.zeros((0, neurons))  # input channel -> neuron currents
            features = neurons
        else:
            features = 0  # grows with the sense channels
        self.critic = np.zeros(features + 1)  # +1: a bias input that is always 1
        self.critic_trace = np.zeros(features + 1)
        self.actor = np.zeros((0, features + 1))  # one row per motor element
        self.actor_trace = np.zeros((0, features + 1))
        self.noise = np.zeros(0)
        self.last_phi = None
        self.r_bar, self.r_bar_rate = 0.0, 1.0 / (r_bar_s / 0.02)
        self.power = 1.0  # running mean of |features|^2, to normalise learning steps

        # Watchable numbers.
        self.td_abs, self.rate_hz, self.value = 0.0, 0.0, 0.0

    # ---- plugs ----------------------------------------------------------------------

    def attach(self, port: Port) -> None:
        new = self.board.attach(port)
        if not new:
            return  # a returning port keeps its slots, projections and learned weights
        if port.kind == "sensor":
            # Four channels per element: ON and OFF of its value, and the change of each.
            channels = 4 * port.size
            if self.use_core:
                rows = np.zeros((channels, self.net.config.N))
                for row in rows:
                    row[self.rng.choice(self.excitatory, self.fan_in, replace=False)] = self.gain
                self.projection = np.vstack([self.projection, rows])
            else:  # without a core every channel is a readout feature of its own
                self._grow_features(len(self.critic) - 1 + channels)
        else:
            m = self.board.motor_size
            self.actor = grown(self.actor, (m, self.actor.shape[1]))  # new motors start at zero
            self.actor_trace = grown(self.actor_trace, (m, self.actor.shape[1]))
            self.noise = grown(self.noise, (m,))

    def _grow_features(self, n):
        """Make room for `n` features, keeping the bias as the last weight."""
        def widen(a):
            out = np.zeros(a.shape[:-1] + (n + 1,))
            out[..., : a.shape[-1] - 1] = a[..., :-1]
            out[..., -1] = a[..., -1]
            return out

        self.critic, self.critic_trace = widen(self.critic), widen(self.critic_trace)
        self.actor, self.actor_trace = widen(self.actor), widen(self.actor_trace)

    def detach(self, name: str) -> None:
        self.board.detach(name)  # weights stay; the slot is masked until it comes back

    # ---- one tick ---------------------------------------------------------------------

    def _channels(self, senses):
        """Senses -> channel activities per element: ON, OFF, and how each of them changed.

        ON = positive part, OFF = negative part of the scaled value. The changes of the
        ON and OFF channels (transient cells) matter for learning: their sum is the
        change of |x|, so a linear critic can see "the offset is shrinking" at once,
        instead of waiting for the slow drop in valence. Change channels are signed.
        """
        present = self.board.mask("sensor")
        x = np.clip(self.sense_scale(self.board.read(senses), present), -4, 4) * present
        on_off = np.stack([np.maximum(x, 0), np.maximum(-x, 0)], axis=1)
        last = grown(self.last_on_off, on_off.shape)
        self.last_on_off = on_off
        change = self.change_scale((on_off - last).ravel(), np.repeat(present, 2))
        change = np.clip(change, -4, 4).reshape(-1, 2) * present[:, None]
        return np.concatenate([on_off, change], axis=1).ravel()  # element-major: a new sensor only appends

    def _run_core(self, channels):
        """Drive the spiking network for one tick and return its spike traces."""
        current = channels @ self.projection
        spikes = 0
        for _ in range(self.substeps):
            spiked = self.net.step(current)
            self.trace *= self.decay
            self.trace[spiked] += 1.0
            spikes += spiked.sum()
        self.rate_hz += 0.01 * (spikes / len(self.trace) / 0.02 - self.rate_hz)
        return self.trace

    def step(self, senses, valence, dt):
        channels = self._channels(senses)
        raw = self._run_core(channels) if self.use_core else channels
        phi = np.append(np.clip(self.feature_scale(raw), -5, 5), 1.0)
        self.power += 0.01 * (phi @ phi - self.power)

        motors = self.board.mask("actuator")

        # Critic: TD error between what it expected last tick and what came.
        value = float(self.critic @ phi)
        if self.last_phi is not None:
            # Valence is measured against its own running average (r_bar, ~30 s), so the
            # critic only learns what is better or worse than usual. A life has no
            # episodes; without this the critic first spent minutes learning the offset.
            self.r_bar += self.r_bar_rate * (valence - self.r_bar)
            td = (valence - self.r_bar) + self.gamma * value - self.critic @ self.last_phi
            # Normalised step: one update moves V(last features) by critic_rate * td at
            # most, however large or correlated the features are. Without this the
            # critic blew up whenever the body sat still (all features constant and far
            # from their means), and its huge TD errors wrecked the actor.
            reach = max(self.critic_trace @ self.last_phi, self.last_phi @ self.last_phi)
            self.critic += self.critic_rate * td / reach * self.critic_trace
            # Three-factor rule: dopamine (td) x eligibility (wiggle x presynaptic activity).
            plugged = motors[:, None]  # an unplugged motor's leftover eligibility must not touch it
            self.actor += self.actor_rate / self.power * np.clip(td, -2, 2) * self.actor_trace * plugged
            # Slow forgetting: where the valence is flat (e.g. pinned in a far corner)
            # there is no dopamine to learn from, and a saturated policy would stay stuck
            # forever. Decay lets it relax back towards pure exploration. Only motors
            # that are plugged in forget; an unplugged one keeps its weights for later.
            self.actor[motors] *= 1.0 - dt / self.forget_s
            self.td_abs += 0.001 * (abs(td) - self.td_abs)
            value = float(self.critic @ phi)
        self.last_phi = phi
        self.value = value

        # Actor: mean command from the readout, plus slow exploration noise.
        mean = np.tanh(self.actor @ phi)
        keep = np.exp(-dt / self.noise_s)
        self.noise = keep * self.noise + np.sqrt(1 - keep**2) * self.sigma * self.rng.standard_normal(len(self.noise))
        command = np.clip(mean + self.noise, -1, 1)

        # Eligibility traces fade, then take this tick's pairing.
        self.critic_trace = self.gamma * self.lam_critic * self.critic_trace + phi
        # The wiggle is the noise before clipping: zero-mean, so a biased critic cannot
        # push the commands into saturation (clipped wiggles are lopsided near +-1).
        wiggle = self.noise / self.sigma * motors  # unplugged motors learn nothing
        self.actor_trace = self.gamma * self.lam_actor * self.actor_trace + np.outer(wiggle, phi)
        return self.board.write(command)

    def stats(self):
        out = {"td_abs": self.td_abs, "value": self.value, "actor_norm": float(np.abs(self.actor).sum())}
        if self.use_core:
            out["rate_hz"] = self.rate_hz
        return out


BRAIN = Spiker
