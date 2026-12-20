import numpy as np
from lab.brains.reinforcer import Reinforcer
from lab.brains.spiker import Spiker
from lab.life import live
from lab.suite import LIVES, Performance, segment_means

def run_with_refs(life, seed=0):
    refs = {}
    for pol in ("expert", "random", "still"):
        r = live(life, seed, policy=pol)
        refs[pol] = segment_means(r)
    return refs

print("=== 1. REINFORCER ON MOTOR_FLIP (seed 0) ===")
life = LIVES["motor_flip"]
refs = run_with_refs(life, 0)
brain = Reinforcer(seed=0)
snaps = []
def watch_r(tick, world, senses, actions, valence):
    if tick % 3000 == 0 and tick > 0:
        snaps.append((
            tick // 50,
            round(float(np.linalg.norm(brain.policy[0])), 2),
            round(float(np.linalg.norm(brain.policy[1])), 2),
            round(float(brain.policy[0, :10].dot(brain.policy[0, :10])**0.5), 2),
            round(float(brain.log["actor_step"]), 5),
            round(float(brain.log["step"]), 5),
            round(float(np.sqrt(brain.return_var)), 2),
            round(float(np.mean(np.abs(np.tanh(brain.policy @ brain.features)))), 3) if brain.features is not None else 0,
        ))
rec = live(life, 0, brain=brain, watch=watch_r)
perf = Performance([rec], [refs])
print(f"motor_flip: before={perf(0, last=1):.2f} after={perf(1):.2f} after_final={perf(1, last=3):.2f} back={perf(2, first=0.5):.2f}")
for s in snaps:
    print(f"  t={s[0]:4d}s |W0|={s[1]:5.2f} |W1|={s[2]:5.2f} |W0_lin|={s[3]:5.2f} a_step={s[4]:.5f} c_step={s[5]:.5f} ret_std={s[6]:5.2f} |mu|={s[7]:.3f}")

print("\n=== 2. REINFORCER ON ARM, CARTPOLE, DRONE (seed 0, stats) ===")
for wname in ("cartpole", "arm", "drone", "forager"):
    life = LIVES[wname]
    refs = run_with_refs(life, 0)
    brain = Reinforcer(seed=0)
    mu_abs = []
    td_abs = []
    a_steps = []
    c_steps = []
    def watch_w(tick, world, senses, actions, valence):
        if tick % 100 == 0 and brain.features is not None:
            mu_abs.append(float(np.mean(np.abs(np.tanh(brain.policy @ brain.features)))))
            td_abs.append(abs(float(brain.log["delta"])))
            a_steps.append(float(brain.log["actor_step"]))
            c_steps.append(float(brain.log["step"]))
    rec = live(life, 0, brain=brain, watch=watch_w)
    perf = Performance([rec], [refs])
    # check fraction of policy norm in linear vs cells
    n_lin = 1 + 2 * brain.n_inputs
    lin_norm = float(np.linalg.norm(brain.policy[:, :n_lin]))
    cell_norm = float(np.linalg.norm(brain.policy[:, n_lin:]))
    v_lin = float(np.linalg.norm(brain.value[:n_lin]))
    v_cell = float(np.linalg.norm(brain.value[n_lin:]))
    print(f"  {wname:10s}: final={perf(0, last=5):+.2f} |W_lin|={lin_norm:.2f} |W_cell|={cell_norm:.2f} |V_lin|={v_lin:.2f} |V_cell|={v_cell:.2f} ret_std={np.sqrt(brain.return_var):.2f} mean|mu|={np.mean(mu_abs[-100:]):.3f} mean|td|={np.mean(td_abs[-100:]):.4f} a_step={np.mean(a_steps[-100:]):.5f}")

print("\n=== 3. SPIKER NO-CORE vs CORE: TEST INNOVATION BUG ===")
# Test if Spiker's failure even without core is caused by crediting total OU noise instead of innovation!
class SpikerInnov(Spiker):
    def step(self, senses, valence, dt):
        channels = self._channels(senses)
        raw = self._run_core(channels) if self.use_core else channels
        phi = np.append(np.clip(self.feature_scale(raw), -5, 5), 1.0)
        self.power += 0.01 * (phi @ phi - self.power)
        motors = self.board.mask("actuator")
        value = float(self.critic @ phi)
        if self.last_phi is not None:
            self.r_bar += self.r_bar_rate * (valence - self.r_bar)
            td = (valence - self.r_bar) + self.gamma * value - self.critic @ self.last_phi
            reach = max(self.critic_trace @ self.last_phi, self.last_phi @ self.last_phi)
            self.critic += self.critic_rate * td / reach * self.critic_trace
            plugged = motors[:, None]
            self.actor += self.actor_rate / self.power * np.clip(td, -2, 2) * self.actor_trace * plugged
            self.actor[motors] *= 1.0 - dt / self.forget_s
            self.td_abs += 0.001 * (abs(td) - self.td_abs)
            value = float(self.critic @ phi)
        self.last_phi = phi
        self.value = value
        mean = np.tanh(self.actor @ phi)
        keep = np.exp(-dt / self.noise_s)
        innov = self.rng.standard_normal(len(self.noise))
        self.noise = keep * self.noise + np.sqrt(1 - keep**2) * self.sigma * innov
        command = np.clip(mean + self.noise, -1, 1)
        self.critic_trace = self.gamma * self.lam_critic * self.critic_trace + phi
        wiggle = innov * motors  # innovation only!
        self.actor_trace = self.gamma * self.lam_actor * self.actor_trace + np.outer(wiggle, phi)
        return self.board.write(command)

life = LIVES["tracker"]
refs = run_with_refs(life, 0)
for label, cls, kw in [
    ("spiker nocore orig", Spiker, dict(seed=0, core=False)),
    ("spiker nocore innov", SpikerInnov, dict(seed=0, core=False)),
    ("spiker nocore innov s=0.3", SpikerInnov, dict(seed=0, core=False, sigma=0.3)),
]:
    rec = live(life, 0, brain=cls(**kw))
    perf = Performance([rec], [refs])
    print(f"  {label:28s}: learn={perf(0):+.2f} final={perf(0, last=5):+.2f}")
