import numpy as np
from lab.brains.planner import Planner
from lab.life import live
from lab.suite import LIVES, Performance, segment_means

def run_with_refs(life, seed):
    return {pol: segment_means(live(life, seed, policy=pol)) for pol in ("expert", "random", "still")}

for seed in [1, 2]:
    print(f"=== PLUG_MOTOR seed {seed} ===", flush=True)
    brain = Planner(seed=seed)
    life = LIVES["plug_motor"]
    refs = run_with_refs(life, seed)
    def watch(tick, world, senses, actions, valence):
        if tick in (29999, 30001, 30050, 30500, 31500, 33000, 36000, 42000, 48000, 54000, 59999):
            ux = actions["thrust_x"][0]
            uy = actions.get("thrust_y", np.array([np.nan]))[0]
            u_cols = [c for c, n in enumerate(brain.fwd_layout.order) if n[0] == "u"]
            u1_w = np.round(brain.fwd.W[:, u_cols[1]], 4).tolist() if len(u_cols) > 1 else []
            print(f"  t={tick//50:4d}s pos=({world.pos[0]:+.2f},{world.pos[1]:+.2f}) tgt=({world.target[0]:+.2f},{world.target[1]:+.2f}) u=({ux:+.2f},{uy:+.2f}) v={valence:+.2f} bab={brain.log['babble']:.3f} noise={np.round(brain.fwd.noise,6).tolist()} u1_W={u1_w}", flush=True)
    rec = live(life, seed, brain=brain, watch=watch)
    perf = Performance([rec], [refs])
    print(f"  RESULT seed {seed}: before={perf(0, last=3):.2f} after={perf(1):.2f} after_final={perf(1, last=5):.2f}", flush=True)
