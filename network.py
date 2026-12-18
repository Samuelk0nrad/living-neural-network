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
    tau_stdp: float = 20.0    # trace decay time (ms)
    A_plus: float = 0.004     # strengthen step (mV)
    A_minus: float = 0.0042   # weaken step: slightly larger, for stability
    w_max: float = 0.8        # cap, 2 × J
    plastic: bool = True      # so you can switch learning 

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
        self.plastic_mask = self.connected & exc[:, None] & exc[None, :]   # E→E synapses only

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

        spiked = self.v > self.config.v_threshold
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
            self.W_exc[spiked, :] += self.x_pre[None, :] * c.A_plus * self.plastic_mask[spiked, :];
            self.W_exc[:, arrived] -= self.x_post[:, None] * c.A_minus * self.plastic_mask[:, arrived];
            np.clip(self.W_exc, 0, c.w_max, out=self.W_exc)
            pass
            # weeken

        self.x_pre[arrived] += 1
        self.x_post[spiked] += 1


        self.refractory[spiked] = self.config.refractory_period
        return spiked
