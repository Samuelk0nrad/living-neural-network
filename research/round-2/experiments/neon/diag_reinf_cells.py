import numpy as np
from lab.brains.reinforcer import Reinforcer
from lab.life import live
from lab.suite import LIVES, Performance, segment_means

# Check TWO hypotheses on Reinforcer:
# 1. Why does arm fail (+0.10)? Check effective learning speed of linear vs cell weights,
#    and test RMSProp / Adam / per-feature adaptive step size (or normalizing cells separately).
# 2. Why does cartpole fail (-0.05)? Check what happens with smaller sigma & no feel=True vs feel=True.
class RMSReinforcer(Reinforcer):
    """Per-weight RMSProp-normalized step sizes on top of Reinforcer."""
    def __init__(self, seed=0, rms_beta=0.999, rms_eps=1e-4, actor_rms_lr=0.002, critic_rms_lr=0.005, **kw):
        super().__init__(seed=seed, **kw)
        self.rms_beta = rms_beta
        self.rms_eps = rms_eps
        self.actor_rms_lr = actor_rms_lr
        self.critic_rms_lr = critic_rms_lr
        self.v_sq = np.zeros(1)
        self.p_sq = np.zeros((0, 1))

    def _grow_features(self, n):
        start = super()._grow_features(n)
        F, M = self.n_features, self.board.motor_size
        from lab.plugs import grown
        self.v_sq = grown(self.v_sq, (F,))
        self.p_sq = grown(self.p_sq, (M, F))
        return start

    def _build_pending(self):
        super()._build_pending()
        from lab.plugs import grown
        F, M = self.n_features, self.board.motor_size
        self.p_sq = grown(self.p_sq, (M, F))

    def step(self, senses, valence, dt):
        self._build_pending()
        if self.feel:
            senses = {**senses, "valence (inner sense)": np.array([valence])}
        phi = self._features(senses, dt)
        reward = self._scaled(valence)
        motors = self.board.mask("actuator")

        if self.features is not None:
            delta = reward + self.gamma * (self.value @ phi) - self.value @ self.features
            g_v = delta * self.value_trace
            self.v_sq = self.rms_beta * self.v_sq + (1 - self.rms_beta) * (g_v ** 2)
            self.value += self.critic_rms_lr * g_v / (np.sqrt(self.v_sq) + self.rms_eps)
            g_p = delta * self.policy_trace
            self.p_sq = self.rms_beta * self.p_sq + (1 - self.rms_beta) * (g_p ** 2)
            self.policy += (self.actor_rms_lr * g_p / (np.sqrt(self.p_sq) + self.rms_eps)) * motors[:, None]

        mean = np.tanh(self.policy @ phi)
        jitter, expected = self._jitter(dt)
        command = np.clip(mean + self.sigma * jitter, -1, 1) * motors
        surprise = (command - np.clip(mean + self.sigma * expected, -1, 1)) / self.sigma * motors
        fade = self.gamma * self.lam
        self.value_trace = fade * self.value_trace + phi
        self.policy_trace = fade * self.policy_trace + np.outer(surprise, phi)
        self.features = phi
        self.command = command
        return self.board.write(command)

for wname in ("tracker", "arm", "cartpole"):
    life = LIVES[wname]
    refs = {pol: segment_means(live(life, 0, policy=pol)) for pol in ("expert", "random", "still")}
    b0 = Reinforcer(seed=0)
    r0 = live(life, 0, brain=b0)
    p0 = Performance([r0], [refs])
    b1 = RMSReinforcer(seed=0)
    r1 = live(life, 0, brain=b1)
    p1 = Performance([r1], [refs])
    n_lin = 1 + 2 * b1.n_inputs
    print(f"{wname:10s} | base: learn={p0(0):+.2f} final={p0(0,last=5):+.2f} | RMS: learn={p1(0):+.2f} final={p1(0,last=5):+.2f} |W_lin|={np.linalg.norm(b1.policy[:,:n_lin]):.2f} |W_cell|={np.linalg.norm(b1.policy[:,n_lin:]):.2f}", flush=True)
