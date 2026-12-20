"""Spiker2: a fair last test of the owner's living spiking network inside a brain.

Level 1 (branch 3) put the spiking network between the senses and a learner, and got
0.00 everywhere. Two things were wrong at once: the network was drowned by its own
injected noise, so signals did not travel through it, and the learner on top had
defects of its own, so it failed even without the network. This brain repairs the
learner by using the reinforcer's (lab/brains/reinforcer.py, imported, not changed)
and then asks, with matched controls, whether the living network adds anything in
one of three roles:

    role="features"  (A)  the learner sees the senses directly and, beside them,
                          sparse features read from the spiking core
    role="memory"    (B)  the same, with a quieter, more strongly coupled core whose
                          slow state (threshold after-image, slow traces) is read out
    role="explore"   (C)  turned round: the senses bypass the core, and the network's
                          activity is the host learner's exploration noise; its
                          plasticity is switched on only while things go better than
                          expected

Controls, one constructor option each (every comparison is one bench command):

    core=True       the spiking core
    core=False      no core at all (the reinforcer with identical settings)
    core="deaf"     the same spiking network, run the same way and read out the same
                    way, but given no input: features with the same number, sparseness,
                    rates and time structure that carry no information about the senses
    noise="ou"      (role C) the exploration noise is the reinforcer's smooth random
                    noise, matched in strength and smoothness to the network's

The network itself is `network.py` at the repo root, used unchanged and configured
only through its `Config`.
"""

from __future__ import annotations

import numpy as np

from network import Config, Network

from ..plugs import Scaler, grown
from .reinforcer import FEELING, Reinforcer

PRESETS = {
    # The owner's defaults, as level 1 used them.
    "owner": {},
    # Quiet and strongly coupled (Neon S2): a tenth of the injected noise, five times
    # stronger synapses, a mean input just under threshold so that the network is
    # driven by its own spikes and by the senses rather than by its noise.
    "quiet": {"sigma": 0.25, "J": 2.0, "w_max": 4.0, "w_inh_max": 24.0, "mu": 1.45},
}


class Core:
    """The owner's spiking network, with an input projection and readouts.

    Each input channel (a non-negative activity) feeds `fan_in` excitatory neurons with
    `gain` nA per unit of activity. With `local=True` these are the excitatory neurons
    nearest to a random point of the network's unit cube, so that the network's
    distance-dependent wiring connects them among themselves and to their neighbours
    (a cluster); otherwise they are drawn at random. One bench tick (20 ms) is
    `substeps` network steps.

    Readouts after every tick:
        trace   per neuron, spikes filtered with `trace_ms`
        slow    per neuron, spikes filtered with `slow_s`
        theta   per neuron, the adaptive threshold (the homeostatic after-image)
    """

    def __init__(
        self,
        rng,
        neurons=500,
        preset="owner",
        plastic=True,
        homeo=1.0,  # >1 makes threshold adaptation and synaptic scaling that many times slower
        fan_in=20,
        gain=1.0,
        local=False,
        trace_ms=50.0,
        slow_s=1.0,
        step_ms=1.0,
        deaf=False,
    ):
        config = Config(N=neurons, dt=step_ms, delay_steps=max(1, round(2.0 / step_ms)), **PRESETS[preset])
        config.eta /= homeo
        config.eta_s /= homeo
        if not plastic:
            config.plastic, config.eta, config.eta_s = False, 0.0, 0.0
        self.config = config
        # The network draws its own random numbers; seeding it from the brain's rng keeps rule 4.
        self.net = Network(config, seed=int(rng.integers(2**31)))
        self.rng = rng
        self.N = neurons
        self.excitatory = np.flatnonzero(~self.net.inhibitory)
        self.fan_in, self.gain, self.local, self.deaf = fan_in, gain, local, deaf
        self.substeps = max(1, round(20.0 / step_ms))
        self.decay = np.exp(-step_ms / trace_ms)
        self.slow_keep = np.exp(-0.02 / slow_s)
        self.trace = np.zeros(neurons)
        self.slow = np.zeros(neurons)
        self.projection = np.zeros((0, neurons))
        self.groups: list[np.ndarray] = []  # neurons fed by each input channel
        self.driven = np.zeros(neurons, dtype=bool)
        self.rate_hz = 0.0

    def add_inputs(self, n):
        rows = np.zeros((n, self.N))
        for row in rows:
            if self.local:
                centre = self.rng.uniform(0, 1, 3)
                d = np.linalg.norm(self.net.pos[self.excitatory] - centre, axis=1)
                chosen = self.excitatory[np.argsort(d)[: self.fan_in]]
            else:
                chosen = self.rng.choice(self.excitatory, self.fan_in, replace=False)
            row[chosen] = self.gain
            self.groups.append(chosen)
            self.driven[chosen] = True
        self.projection = np.vstack([self.projection, rows])

    def run(self, channels):
        """Drive the network for one 20-ms tick with input activities `channels`."""
        if len(channels) > len(self.projection):
            self.add_inputs(len(channels) - len(self.projection))
        current = None if self.deaf else channels @ self.projection[: len(channels)]
        count = np.zeros(self.N)
        for _ in range(self.substeps):
            spiked = self.net.step(current)
            self.trace *= self.decay
            self.trace[spiked] += 1.0
            count[spiked] += 1.0
        self.slow = self.slow_keep * self.slow + (1 - self.slow_keep) * count / 0.02  # Hz
        self.rate_hz += 0.01 * (count.sum() / self.N / 0.02 - self.rate_hz)
        return self.trace

    @property
    def theta(self):
        return self.net.theta


def on_off(x):
    """Positive and negative part of each value, element-major: [x0+, x0-, x1+, x1-, ...]."""
    return np.stack([np.maximum(x, 0), np.maximum(-x, 0)], axis=1).ravel()


class Spiker2(Reinforcer):
    """The reinforcer's learner, plus the spiking core in one of three roles."""

    def __init__(
        self,
        seed=0,
        role="features",  # "features" (A and B: the core is read beside the senses) or "explore" (C)
        core=True,  # True, False (no core) or "deaf" (same network, no input: matched noise features)
        preset="quiet",  # network configuration, see PRESETS
        neurons=400,
        step_ms=2.0,  # network time step; 10 steps per 20-ms tick
        plastic=True,  # False freezes STDP, inhibitory STDP and homeostasis
        homeo=1.0,  # >1 slows the homeostasis by that factor
        fan_in=20,
        gain=1.0,
        local=True,  # each input channel feeds a spatial cluster of neighbouring neurons
        readout="trace",  # "+"-joined sources: trace (50 ms), slow (1 s rate), theta (threshold after-image)
        active=0.05,  # fraction of neurons per readout block that count as firing
        core_gain=1.0,  # value of the firing core features, relative to the reinforcer's cells
        noise="spikes",  # role C: "spikes" (from the network) or "ou" (matched smooth random noise)
        pool=25,  # role C: neurons per push or pull pool
        gate=True,  # role C: STDP in the network only while the TD error is positive
        **learner,  # passed to the reinforcer unchanged
    ):
        super().__init__(seed, **learner)
        self.role, self.core_kind, self.noise_kind = role, core, noise
        # The core gets its own random stream, drawn even when there is no core, so that
        # every variant explores with the very same noise and builds the same cells.
        core_rng = np.random.default_rng(int(self.rng.integers(2**63)))
        self.core = None
        wanted = (noise == "spikes") if role == "explore" else bool(core)
        if wanted:
            self.core = Core(
                core_rng, neurons, preset, plastic, homeo, fan_in, gain, local,
                step_ms=step_ms, deaf=(core == "deaf"),
            )
        self.sources = readout.split("+")
        self.k = max(1, round(active * neurons))
        self.core_gain, self.pool_size, self.gate = core_gain, pool, gate
        self.block = None
        self.core_scalers = {source: Scaler() for source in self.sources}
        self.change_scale = Scaler()
        self.last_z = np.zeros(0)
        if role == "features" and self.core is not None:
            self.block = self._grow_features(neurons * len(self.sources))
        # Role C state: per motor a push and a pull pool, and the noise pipeline.
        self.pools_pm = np.zeros((0, 2, pool), dtype=int)
        self.raw = np.zeros(0)
        self.smooth = np.zeros(0)
        self.slow_mean = np.zeros(0)
        self.jit_scale = Scaler()
        self.ar_num, self.ar_den = np.zeros(0), np.zeros(0)
        self.last_jit = np.zeros(0)
        self.ar_count = 0
        self.td_smooth = 0.0
        self.stdp_on = 0.0

    # ---------------------------------------------------------------- the core's input

    def _core_channels(self):
        """ON/OFF of every (normalised) sense value and of its change, element-major."""
        z = np.clip(self.z, -4, 4)
        last = grown(self.last_z, z.shape)
        self.last_z = z.copy()
        dz = np.clip(self.change_scale(z - last), -4, 4)
        if self.role == "explore":  # senses bypass the core; it only feels the valence
            keep = np.zeros(len(z), dtype=bool)
            if FEELING in self.board.slots:
                keep[self.board.slots[FEELING]] = True
            z, dz = z * keep, dz * keep
        return np.stack([np.maximum(z, 0), np.maximum(-z, 0), np.maximum(dz, 0), np.maximum(-dz, 0)], axis=1).ravel()

    def _features(self, senses, dt):
        phi = super()._features(senses, dt)
        if self.core is None:
            return phi
        self.core.run(self._core_channels())
        if self.block is None:
            return phi
        N = self.core.N
        value = self.core_gain / np.sqrt(self.k * len(self.sources))
        for i, source in enumerate(self.sources):
            raw = {"trace": self.core.trace, "slow": self.core.slow, "theta": -self.core.theta}[source]
            z = self.core_scalers[source](raw)
            winners = np.argpartition(-z, self.k)[: self.k]
            phi[self.block + i * N + winners] = value
        return phi

    # ---------------------------------------------------------------- role C: exploration

    def _jitter(self, dt):
        if self.role != "explore":
            return super()._jitter(dt)
        M = len(self.noise)
        if len(self.raw) < M:  # a new motor: its own push and pull pools, its own noise state
            new = M - len(self.raw)
            if self.noise_kind == "spikes":
                pools = self.core.rng.choice(self.core.excitatory, (new, 2, self.pool_size))
                self.pools_pm = np.concatenate([self.pools_pm, pools])
            self.raw, self.smooth = grown(self.raw, (M,)), grown(self.smooth, (M,))
            self.slow_mean, self.last_jit = grown(self.slow_mean, (M,)), grown(self.last_jit, (M,))
            self.ar_num, self.ar_den = grown(self.ar_num, (M,)), grown(self.ar_den, (M,), 1.0)
        if self.noise_kind == "spikes":
            tr = self.core.trace
            raw = tr[self.pools_pm[:, 0]].mean(axis=1) - tr[self.pools_pm[:, 1]].mean(axis=1)
        else:
            raw = self.rng.standard_normal(M)
        # The same pipeline for both sources: smooth (noise_tau), take out the slow part
        # (drift_tau), bring to unit spread, and predict the next value from the last
        # (a learned one-step autoregression) so that only the fresh part is credited.
        a = min(1.0, dt / self.noise_tau)
        self.smooth += a * (raw - self.smooth)
        b = min(1.0, dt / self.drift_tau)
        self.slow_mean += b * (self.smooth - self.slow_mean)
        jit = np.clip(self.jit_scale(self.smooth - self.slow_mean), -4, 4)
        self.ar_count += 1
        r = max(1e-3, 1.0 / self.ar_count)
        self.ar_num += r * (jit * self.last_jit - self.ar_num)
        self.ar_den += r * (self.last_jit**2 - self.ar_den)
        rho = np.clip(self.ar_num / np.maximum(self.ar_den, 1e-6), 0, 1)
        expected = rho * self.last_jit
        self.last_jit = jit
        return jit, expected

    def step(self, senses, valence, dt):
        if self.role == "explore" and self.core is not None and self.gate:
            # Dopamine-gated plasticity: STDP runs only while the last half second went
            # better than the critic expected.
            self.td_smooth += 0.04 * (self.log["delta"] - self.td_smooth)
            on = self.td_smooth > 0
            self.core.net.config.plastic = on
            self.stdp_on += 0.001 * (on - self.stdp_on)
        return super().step(senses, valence, dt)

    def stats(self):
        out = super().stats()
        if self.core is not None:
            out["rate_hz"] = self.core.rate_hz
        if self.role == "explore":
            out["stdp_on"] = self.stdp_on
            out["ar_rho"] = float(np.mean(self.ar_num / np.maximum(self.ar_den, 1e-6))) if len(self.ar_num) else 0.0
        return out


BRAIN = Spiker2
