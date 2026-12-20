"""Offline: from the flat random-network vector, keep directions whose change is explained by own motion (CCA), fitted on the first N ticks."""
import numpy as np
from lab.life import Life, Phase, live
from lab.brains.senses import random_network
from lab.api import Port
life = Life("probe", (Phase("tracker", 6, {"camera": False, "retina": True}),))
rows = {"r": [], "t": [], "m": []}
def watch(tick, world, senses, actions, valence):
    rows["r"].append(senses["retina"].copy()); rows["m"].append(senses["motion"].copy())
    rows["t"].append(np.r_[np.clip(world.target - world.pos, -1.6, 1.6), np.clip(world.decoy - world.pos, -1.6, 1.6), valence])
live(life, 0, policy="random", watch=watch)
R, T, M = (np.array(rows[k]) for k in "rtm")
enc = random_network(Port("r", "sensor", 162, "image", (9, 9, 2)), np.random.default_rng(0))
E = np.array([enc(x) for x in R]) - enc(np.zeros(162))
def r2(X, Y):
    X = np.c_[np.ones(len(X)), X]; n = int(0.7 * len(X))
    W = np.linalg.lstsq(X[:n], Y[:n], rcond=None)[0]; err = Y[n:] - X[n:] @ W
    return 1 - (err**2).mean(0) / Y[n:].var(0)
for N in (250, 1000, 3000):
    e, m = E[:N], M[:N]
    dE = np.diff(e, axis=0); mm = m[1:]
    # whiten dE in its top r principal directions
    for r in (16, 32):
        u, s, vt = np.linalg.svd(dE - dE.mean(0), full_matrices=False)
        Wd = vt[:r].T / (s[:r] / np.sqrt(len(dE)))  # D x r whitening
        Z = (dE - dE.mean(0)) @ Wd
        mc = mm - mm.mean(0); Lm = np.linalg.cholesky(mc.T @ mc / len(mc) + 1e-6 * np.eye(mm.shape[1]))
        Mw = mc @ np.linalg.inv(Lm).T
        C = Z.T @ Mw / len(Z)
        a, sv, _ = np.linalg.svd(C, full_matrices=False)
        dirs = Wd @ a  # D x p
        F = E @ dirs
        print(f"N={N} r={r} canonical corr {np.round(sv,2)}  R2 target/decoy/valence {np.round(r2(F, T),2)}")
