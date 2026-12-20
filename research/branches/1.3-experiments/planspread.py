"""While the reflex holds: how different are the planner's 64 plan scores, in units of its temperature?
And does the planner's mean request push toward the target? python planspread.py seed minutes course"""
import sys
import numpy as np
from lab.life import live, Life, Phase
from lab.brains.reflex import Reflex
seed, minutes, course = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
b = Reflex(seed)
P = b.inner
rec = {"spread": [], "best": [], "t": []}
orig_imagine = P._imagine
def imagine(z, d, plans, zmask):
    score = orig_imagine(z, d, plans, zmask)
    ticks = (1 - P.gamma ** P.H) / (1 - P.gamma)
    unit = P.temperature * ticks * np.sqrt(P.vstat[1] + 1e-2)
    if b.engaged:
        rec["spread"].append(np.std(score) / unit)
        rec["best"].append((score.max() - np.median(score)) / unit)
        rec["t"].append(b.tick)
    return score
P._imagine = imagine
approach = []
def watch(t, w, s, a, v):
    if b.engaged and w.down == 0:
        to = w.target - w.pos
        dist = np.linalg.norm(to)
        approach.append((t, float(w.vel @ to / max(dist, 1e-9)), float(np.linalg.norm(w.vel)), dist))
live(Life("x", (Phase("quad", minutes, {"course": course}),)), seed, b, watch=watch)
sp, be, tt = np.array(rec["spread"]), np.array(rec["best"]), np.array(rec["t"])
ap = np.array(approach)
for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)):
    m = (tt >= lo * tt.max()) & (tt < hi * tt.max() + 1)
    a = (ap[:, 0] >= lo * ap[:, 0].max()) & (ap[:, 0] < hi * ap[:, 0].max() + 1)
    print(f"seed {seed} {course} part {lo:.2f}-{hi:.2f}: plan score std / temperature unit: median {np.median(sp[m]):.3f}, best minus median: median {np.median(be[m]):.3f} "
          f"| speed toward target {ap[a,1].mean():+.3f} m/s of speed {ap[a,2].mean():.3f}, mean distance {ap[a,3].mean():.2f} m")
