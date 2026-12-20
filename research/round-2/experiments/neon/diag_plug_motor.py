import numpy as np
from lab.brains.planner import Planner
from lab.life import live
from lab.suite import LIVES, Performance, segment_means

def run_with_refs(life, seed=0):
    refs = {}
    for pol in ("expert", "random", "still"):
        r = live(life, seed, policy=pol)
        refs[pol] = segment_means(r)
    return refs

print("=== PLANNER ON PLUG_MOTOR (seed 0, 1, 2) ===")
for seed in [0]:
    brain = Planner(seed=seed)
    life = LIVES["plug_motor"]
    refs = run_with_refs(life, seed)
    snaps = []
    def watch(tick, world, senses, actions, valence):
        if tick in (29999, 30001, 30050, 30500, 33000, 45000, 59999):
            # Inspect weights of u_0 and u_1 in fwd.W, and val.W on camera x, y
            # Also check actual puck pos, target, actions
            uy = actions.get("thrust_y", np.array([np.nan]))[0]
            ux = actions["thrust_x"][0]
            # check noise vector of fwd
            snaps.append((
                tick,
                round(float(world.pos[0]), 2), round(float(world.pos[1]), 2),
                round(float(world.target[0]), 2), round(float(world.target[1]), 2),
                round(float(ux), 2), round(float(uy), 2),
                np.round(brain.fwd.noise, 6).tolist(),
                round(float(brain.log["babble"]), 3),
                round(float(np.linalg.norm(brain.val.W)), 3),
                np.round(brain.val.W[0, :15], 2).tolist(),
            ))
    rec = live(life, seed, brain=brain, watch=watch)
    perf = Performance([rec], [refs])
    print(f"seed {seed}: before={perf(0, last=3):.2f} after={perf(1):.2f} after_final={perf(1, last=5):.2f}")
    # Print fwd_layout names for u
    u_cols = [(c, n) for c, n in enumerate(brain.fwd_layout.order) if n[0] == "u"]
    print("  u cols:", u_cols)
    for c, n in u_cols:
        print(f"  fwd.W[:, {n}] =", np.round(brain.fwd.W[:, c], 4))
        print(f"  fwd.P[{n}, {n}] =", round(float(brain.fwd.P[c, c]), 5))
    # Print val_layout names and weights
    print("  val weights:", [(n, round(float(brain.val.W[0, c]), 3)) for c, n in enumerate(brain.val_layout.order)])
    for s in snaps:
        print(f"  tick={s[0]:5d} pos=({s[1]:+.2f},{s[2]:+.2f}) tgt=({s[3]:+.2f},{s[4]:+.2f}) u=({s[5]:+.2f},{s[6]:+.2f}) bab={s[8]} fwd_noise={s[7]}")

print("\n=== PLANNER ON TWO_BODIES (seed 0, 1, 2) ===")
for seed in [0]:
    brain = Planner(seed=seed)
    life = LIVES["two_bodies"]
    refs = run_with_refs(life, seed)
    rec = live(life, seed, brain=brain)
    perf = Performance([rec], [refs])
    c = perf.curve()
    print(f"seed {seed}: a_tr={perf(0, last=1):.2f} a_bk={perf(2, first=0.5):.2f} b_tr={perf(1, last=1):.2f} b_bk={perf(3, first=0.5):.2f}")
    print("  phase0 (tracker 10m, 1m bins):", [round(float(np.mean(c[i:i+6])), 2) for i in range(0, 60, 6)])
    print("  phase2 (tracker back 5m, 1m bins):", [round(float(np.mean(c[120+i:120+i+6])), 2) for i in range(0, 30, 6)])
