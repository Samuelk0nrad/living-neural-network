import sys
import numpy as np
from lab.life import Life, Phase, live
from lab.brains.senses import Picture, Hearing

minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 6
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
life = Life("probe", (Phase("tracker", minutes, {"camera": False, "ears": True}),))
rows = {"ears": [], "truth": []}
def watch(tick, world, senses, actions, valence):
    rows["ears"].append(senses["ears"].copy())
    rows["truth"].append(np.r_[world.target - world.pos, world.decoy - world.pos, valence, np.linalg.norm(world.target-world.pos)])
live(life, seed, policy="random", watch=watch)
ears, truth = (np.array(rows[k]) for k in ("ears", "truth"))
T = len(truth)
def r2(X, Y, ridge=1e-3):
    X = np.c_[np.ones(len(X)), X]
    n = int(0.7 * len(X))
    A = X[:n].T @ X[:n] + ridge * n * np.diag(np.r_[0, np.ones(X.shape[1] - 1)])
    W = np.linalg.solve(A, X[:n].T @ Y[:n])
    err = Y[n:] - X[n:] @ W
    return 1 - (err**2).mean(0) / Y[n:].var(0)
def show(name, X):
    a = r2(X, truth)
    print(f"{name:36s} n={X.shape[1]:4d}  target x {a[0]:+.2f} y {a[1]:+.2f}  decoy x {a[2]:+.2f} y {a[3]:+.2f}  valence {a[4]:+.2f} dist {a[5]:+.2f}")
def run(front, data):
    return np.array([front(x) for x in data])
for ticks in (1, 2, 4):
    for bands in (4, 6, 8, 12, 16):
        h = Hearing((4, 16), ticks, bands)
        show(f"ticks={ticks} bands={bands} (got {h.groups.shape[1]})", run(h, ears))
