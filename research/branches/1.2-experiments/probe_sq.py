"""Squeezer variants for the random-network stand-in, read by a straight-line fit."""
import sys
import numpy as np
from lab.life import Life, Phase, live
from lab.brains.senses import Squeeze, random_network, Picture
from lab.api import Port

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
life = Life("probe", (Phase("tracker", 6, {"camera": False, "retina": True}),))
rows = {"retina": [], "truth": []}
def watch(tick, world, senses, actions, valence):
    rows["retina"].append(senses["retina"].copy())
    rows["truth"].append(np.r_[np.clip(world.target - world.pos, -1.6, 1.6), np.clip(world.decoy - world.pos, -1.6, 1.6), valence])
live(life, seed, policy="random", watch=watch)
retina, truth = (np.array(rows[k]) for k in ("retina", "truth"))
def r2(X, Y, ridge=1e-3):
    X = np.c_[np.ones(len(X)), X]
    n = int(0.7 * len(X))
    A = X[:n].T @ X[:n] + ridge * n * np.diag(np.r_[0, np.ones(X.shape[1] - 1)])
    W = np.linalg.solve(A, X[:n].T @ Y[:n])
    err = Y[n:] - X[n:] @ W
    return 1 - (err**2).mean(0) / Y[n:].var(0)
def show(name, X):
    a = r2(X, truth)
    print(f"{name:40s} n={X.shape[1]:4d}  target x {a[0]:+.2f} y {a[1]:+.2f}  decoy x {a[2]:+.2f} y {a[3]:+.2f}  valence {a[4]:+.2f}", flush=True)
port = Port("r", "sensor", 162, "image", (9, 9, 2))
enc = random_network(port, np.random.default_rng(0))
E = np.array([enc(x) for x in retina])
show("random net raw", E)
for k in (8, 12, 16, 24, 32):
    for fit in (250, 1000):
        for how in ("pca", "random"):
            sq = Squeeze(enc, 162, np.random.default_rng(1), k, fit, how)
            F = np.array([sq(x) for x in retina])
            show(f"k={k} fit={fit} {how}", F)
from lab.brains.senses import random_convolution
conv = random_convolution(port, np.random.default_rng(0))
blank = conv(np.zeros(162))
M = np.array([conv(x) - blank for x in retina])
show("random conv map raw (324)", M.reshape(len(M), -1))
for grid in (0, 3):
    pic = Picture(blank.shape, grid)
    show(f"random conv -> picture moments grid={grid}", np.array([pic(m) for m in M]))
show("direct picture moments", np.array([Picture((9, 9, 2))(x) for x in retina]))
