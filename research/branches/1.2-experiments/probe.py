"""How well can the truth be read off the front-end features by a straight-line fit?

The tracker with both retina and ears, driven by the random wanderer for some minutes.
Truth: target - puck (x, y), decoy - puck, and the valence. Ridge fit on the first 70 %,
R^2 on the last 30 %.
"""
import sys
import numpy as np
from lab.life import Life, Phase, live
from lab.brains.senses import Picture, Hearing, Squeeze, random_network
from lab.api import Port

minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 6
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
life = Life("probe", (Phase("tracker", minutes, {"camera": False, "retina": True, "ears": True}),))
rows = {"retina": [], "ears": [], "truth": []}

def watch(tick, world, senses, actions, valence):
    rows["retina"].append(senses["retina"].copy())
    rows["ears"].append(senses["ears"].copy())
    rows["truth"].append(np.r_[world.target - world.pos, world.decoy - world.pos, valence])

live(life, seed, policy="random", watch=watch)
retina, ears, truth = (np.array(rows[k]) for k in ("retina", "ears", "truth"))
T = len(truth)
clipped = truth.copy(); clipped[:, :4] = np.clip(clipped[:, :4], -1.6, 1.6)

def r2(X, Y, ridge=1e-3):
    X = np.c_[np.ones(len(X)), X]
    n = int(0.7 * len(X))
    A = X[:n].T @ X[:n] + ridge * n * np.diag(np.r_[0, np.ones(X.shape[1] - 1)])
    W = np.linalg.solve(A, X[:n].T @ Y[:n])
    err = Y[n:] - X[n:] @ W
    return 1 - (err**2).mean(0) / Y[n:].var(0)

def show(name, X):
    a = r2(X, clipped)
    print(f"{name:34s} n={X.shape[1]:4d}  target x {a[0]:+.2f} y {a[1]:+.2f}   decoy x {a[2]:+.2f} y {a[3]:+.2f}   valence {a[4]:+.2f}")

def run(front, data):
    return np.array([front(x) for x in data])

print(f"{T} ticks, random wanderer, seed {seed}; R^2 on held-out last 30 % (target/decoy offsets clipped to the picture)")
show("retina raw pixels", retina)
for grid in (0, 3):
    show(f"picture moments grid={grid}", run(Picture((9, 9, 2), grid), retina))
show("picture centre only", run(Picture((9, 9, 2), 0, ("centre",)), retina))
show("picture mass+peak+centre", run(Picture((9, 9, 2), 0, ("mass", "peak", "centre")), retina))
show("picture pooled 3x3 only", run(Picture((9, 9, 2), 3, ()), retina))
rng = np.random.default_rng(0)
enc = random_network(Port("r", "sensor", 162, "image", (9, 9, 2)), rng)
show("random net 256 (raw)", np.array([enc(x) for x in retina]))
for how in ("pca", "random"):
    sq = Squeeze(enc, 162, np.random.default_rng(1), 12, 250, how)
    f = run(sq, retina)
    show(f"random net -> squeeze 12 {how}", f[250:] if False else f)
print()
show("ears raw samples (1 tick)", ears)
stack = np.concatenate([np.roll(ears, k, axis=0) for k in range(4)], axis=1)
show("ears raw samples (4 ticks)", stack)
show("ears |raw| per mic", np.abs(ears.reshape(T, 4, 16)).mean(2))
for ticks in (1, 2, 4, 8):
    for bands in (8,):
        show(f"hearing ticks={ticks} bands={bands}", run(Hearing((4, 16), ticks, bands), ears))
show("hearing ticks=4 bands=8 relative", run(Hearing((4, 16), 4, 8, True), ears))
show("hearing ticks=4 bands=4", run(Hearing((4, 16), 4, 4), ears))
show("hearing ticks=4 bands=12", run(Hearing((4, 16), 4, 12), ears))
