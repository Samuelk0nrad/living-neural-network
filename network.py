import numpy as np
import numpy.random as rng
from dataclasses import dataclass


@dataclass
class Config:
    N: int = 1000
    p_max: float = 0.95  # maximum connection probability
    lam: float = 0.25  # length scale of the connection probability
    J: float = 0.4
    g: float = 6.0
    ip: float = 0.2
    E_inh: float = -80.0  # inhibitory reversal potential (mV): the floor
    v_rest: float = -65.0  # Resting potential (mV)
    v_threshold: float = -50.0  # Spike threshold (mV)
    v_reset: float = -70.0  # Reset potential after spike (mV)
    R: float = 10.0  # Membrane resistance (MΩ)
    tau: float = 10.0  # Membrane time constant (ms)
    refractory_period: float = 2.0  # ms
    delay_steps: int = 15
    dt: float = 0.1  # time step (ms)
    mu: float = 1.0  # mean input current (nA)
    sigma: float = 2.5

    ## -- STDP --
    tau_stdp: float = 20.0  # trace decay time (ms)
    A_plus: float = 0.004  # strengthen step (mV)
    A_minus: float = 0.0042  # weaken step: slightly larger, for stability
    w_max: float = 0.8  # cap, 2 × J
    plastic: bool = True  # so you can switch learning

    ## -- Inhibitory STDP (Vogels et al. 2011), I→E synapses --
    eta_inh: float = 0.01  # learning rate (mV)
    w_inh_max: float = 6.0  # cap: 2 × g × J

    ## -- Homeostasis --
    rate_target: float = 15.0  # target firing rate (Hz)
    tau_homeo: float = 1000.0  # homeostatic decay time (ms)
    eta: float = 1e-4  # homeostatic learning rate
    min_theta: float = -55.0  # minimum threshold (mV)
    max_theta: float = -40.0  # maximum threshold (mV)
    eta_s: float = 1e-4  # synaptic scaling learning rate


class Network:
    def __init__(self, config: Config, seed=42):
        self.config = config
        self.rng = np.random.default_rng(seed)

        ## ---- create connectivity matrix ----
        self.pos = self.rng.uniform(0, 1, size=(config.N, 3))
        d = np.linalg.norm(self.pos[:, None, :] - self.pos[None, :, :], axis=-1)
        p = config.p_max * np.exp(-d / config.lam)
        self.connected = self.rng.random((config.N, config.N)) < p
        np.fill_diagonal(self.connected, False)

        ## --- mark inhabitory neurons ---
        self.inhibitory = np.zeros(config.N, dtype=bool)
        self.indices = self.rng.choice(
            config.N, size=int(config.ip * config.N), replace=False
        )
        self.inhibitory[self.indices] = True

        self.W = self.connected * config.J  # J ≈ 0.2–0.5 mV
        self.W[:, self.inhibitory] *= -config.g

        self.W_exc = np.where(self.W > 0, self.W, 0.0)  # excitatory weights
        self.W_inh = np.where(
            self.W < 0, -self.W, 0.0
        )  # inhibitory weights, as positive strengths

        self.v = self.rng.uniform(config.v_reset, config.v_threshold, config.N)

        self.refractory = np.zeros(
            config.N
        )  # time left in refractory period for each neuron

        self.buffer = np.zeros((config.delay_steps, config.N), dtype=bool)

        self.x_pre = np.zeros(config.N)
        self.x_post = np.zeros(config.N)
        exc = ~self.inhibitory
        # Hebbian STDP: every synapse from an excitatory neuron (E→E and E→I)
        self.plastic_mask = self.connected & exc[None, :]
        self.ee_mask = self.plastic_mask & exc[:, None]  # E→E only, for statistics
        # Inhibitory STDP: synapses from inhibitory onto excitatory neurons (I→E)
        self.ie_mask = self.connected & exc[:, None] & self.inhibitory[None, :]

        self.theta = np.full(config.N, config.v_threshold)
        self.rate_est = np.full(config.N, config.rate_target)

        self.step_count = 0

    def step(self, I_stim=None):
        c = self.config
        I = c.mu + c.sigma * self.rng.standard_normal(c.N) / np.sqrt(c.dt)
        if I_stim is not None:
            I = I + I_stim

        dvdt = (-(self.v - self.config.v_rest) + self.config.R * I) / self.config.tau

        exc = self.W_exc @ self.buffer[0]  # excitatory kick, same as before
        inh = self.W_inh @ self.buffer[0]  # inhibitory strength
        scale = (self.v - self.config.E_inh) / (
            self.config.v_rest - self.config.E_inh
        )  # how far v is from the floor
        self.v = self.v + dvdt * self.config.dt + exc - inh * scale

        self.v[self.refractory > 0] = (
            self.config.v_reset
        )  # keep neurons in refractory at reset potential
        self.refractory[self.refractory > 0] -= (
            self.config.dt
        )  # decrease refractory time left

        spiked = self.v > self.theta
        self.v[spiked] = self.config.v_reset

        ## -- shift buffer --
        arrived = self.buffer[0].copy()
        self.buffer[:-1] = self.buffer[1:]
        self.buffer[-1] = spiked

        # -- STDP --
        decay = np.exp(-c.dt / c.tau_stdp)
        self.x_pre *= decay
        self.x_post *= decay

        if c.plastic:
            # Soft bounds: strengthening shrinks as a synapse nears w_max and
            # weakening shrinks as it nears 0, so weights settle in the middle
            # instead of drifting to either end.
            w = self.W_exc[spiked, :]
            self.W_exc[spiked, :] += (
                self.x_pre[None, :]
                * c.A_plus
                * (c.w_max - w)
                / c.w_max
                * self.plastic_mask[spiked, :]
            )
            w = self.W_exc[:, arrived]
            self.W_exc[:, arrived] -= (
                self.x_post[:, None]
                * c.A_minus
                * w
                / c.w_max
                * self.plastic_mask[:, arrived]
            )
            self.W_exc[spiked, :] = np.clip(self.W_exc[spiked, :], 0, c.w_max)
            self.W_exc[:, arrived] = np.clip(self.W_exc[:, arrived], 0, c.w_max)

            # Inhibitory STDP: spikes close together (either order) strengthen
            # inhibition, every inhibitory spike on its own weakens it by alpha.
            # They cancel when the target fires at rate_target, so each neuron
            # learns just enough inhibition to balance its excitation.
            # W_inh holds positive strengths: += means more inhibition.
            alpha = 2 * (c.rate_target / 1000) * c.tau_stdp
            self.W_inh[spiked, :] += (
                c.eta_inh * self.x_pre[None, :] * self.ie_mask[spiked, :]
            )
            self.W_inh[:, arrived] += (
                c.eta_inh * (self.x_post[:, None] - alpha) * self.ie_mask[:, arrived]
            )
            self.W_inh[spiked, :] = np.clip(self.W_inh[spiked, :], 0, c.w_inh_max)
            self.W_inh[:, arrived] = np.clip(self.W_inh[:, arrived], 0, c.w_inh_max)

        self.x_pre[arrived] += 1
        self.x_post[spiked] += 1

        ## -- Homeostasis --
        self.rate_est *= np.exp(-c.dt / c.tau_homeo)
        self.rate_est[spiked] += 1000 / c.tau_homeo
        self.theta += c.eta * (self.rate_est - c.rate_target) * c.dt
        np.clip(self.theta, c.min_theta, c.max_theta, out=self.theta)
        self.step_count += 1
        if self.step_count % 1000 == 0:  # every 100 ms
            factor = 1 + c.eta_s * (c.rate_target - self.rate_est)  # one per neuron
            self.W_exc *= np.where(self.plastic_mask, factor[:, None], 1.0)
            np.clip(self.W_exc, 0, c.w_max, out=self.W_exc)

        self.refractory[spiked] = self.config.refractory_period
        return spiked
