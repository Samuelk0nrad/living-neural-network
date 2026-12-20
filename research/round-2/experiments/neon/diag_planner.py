import numpy as np
from lab.brains.planner import Planner
from lab.life import live
from lab.suite import LIVES, Performance, segment_means
from lab.worlds import WORLDS

def run_with_refs(life, seed=0):
    refs = {}
    for pol in ("expert", "random", "still"):
        r = live(life, seed, policy=pol)
        refs[pol] = segment_means(r)
    return refs

# 1. Diagnose arm degradation over time
print("=== 1. PLANNER ON ARM ===")
for seed in [0, 1]:
    brain = Planner(seed=seed)
    life = LIVES["arm"]
    refs = run_with_refs(life, seed)
    logs = []
    def watch(tick, world, senses, actions, valence):
        if tick % 3000 == 0 and tick > 0:
            # check joint limits, W norms, P diag, fwd/val err
            W_f = brain.fwd.W
            W_v = brain.val.W
            P_f = np.diag(brain.fwd.P)
            P_v = np.diag(brain.val.P)
            u_cmd = actions["muscles"]
            logs.append((
                tick // 50,
                round(float(np.mean(world.angles)), 2),
                round(float(np.linalg.norm(W_f)), 2),
                round(float(np.linalg.norm(W_v)), 2),
                round(float(P_f.max()), 2),
                round(float(P_f.min()), 4),
                round(float(P_v.max()), 2),
                round(float(brain.log["fwd_err"]), 5),
                round(float(brain.log["val_err"]), 4),
                round(float(brain.log["babble"]), 3),
                round(float(np.sqrt(brain.vstat[1])), 3),
                np.round(world.angles, 2).tolist(),
                np.round(u_cmd, 2).tolist(),
            ))
    rec = live(life, seed, brain=brain, watch=watch)
    perf = Performance([rec], [refs])
    curve = perf.curve()
    # average every 12 bins (2 min)
    bins2m = [round(float(np.mean(curve[i:i+12])), 2) for i in range(0, len(curve), 12)]
    print(f"seed {seed}: final={perf(0, last=5):.2f} learn={perf(0):.2f} 2min_bins={bins2m}")
    for row in logs[::2]:
        print("  t=%4ds |Wf|=%.2f |Wv|=%.2f Pf=[%.4f,%.2f] Pvmax=%.2f ferr=%.5f verr=%.4f bab=%.3f vstd=%.3f ang=%s u=%s" % (
            row[0], row[2], row[3], row[5], row[4], row[6], row[7], row[8], row[9], row[10], row[11], row[12]
        ))
