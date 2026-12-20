"""Front end apart from any brain: R^2 of a straight-line fit (ridge, first 70 % -> last 30 %)
from features to the truth, tracker with retina and ears, random wanderer, 6 min, mean over seeds."""
import numpy as np
from lab.life import Life, Phase, live
from lab.brains.senses import Picture, Hearing, Squeeze, random_network, random_convolution
from lab.api import Port

def r2(X, Y, ridge=1e-3):
    X = np.c_[np.ones(len(X)), X]
    n = int(0.7 * len(X))
    A = X[:n].T @ X[:n] + ridge * n * np.diag(np.r_[0, np.ones(X.shape[1] - 1)])
    W = np.linalg.solve(A, X[:n].T @ Y[:n])
    err = Y[n:] - X[n:] @ W
    return 1 - (err**2).mean(0) / Y[n:].var(0)

rows = {}
for seed in (0, 1, 2):
    life = Life("probe", (Phase("tracker", 6, {"camera": False, "retina": True, "ears": True}),))
    data = {"retina": [], "ears": [], "truth": []}
    def watch(tick, world, senses, actions, valence):
        data["retina"].append(senses["retina"].copy()); data["ears"].append(senses["ears"].copy())
        data["truth"].append(np.r_[np.clip(world.target - world.pos, -1.6, 1.6), np.clip(world.decoy - world.pos, -1.6, 1.6), valence])
    live(life, seed, policy="random", watch=watch)
    R, E, T = (np.array(data[k]) for k in ("retina", "ears", "truth"))
    run = lambda front, X: np.array([front(x) for x in X])
    port = Port("r", "sensor", 162, "image", (9, 9, 2))
    enc = random_network(port, np.random.default_rng(seed))
    conv = random_convolution(port, np.random.default_rng(seed)); blank = conv(np.zeros(162))
    cands = {
        "picture: raw pixels": R,
        "picture: moments (default)": run(Picture((9, 9, 2)), R),
        "picture: moments + 3x3 pooled": run(Picture((9, 9, 2), 3), R),
        "picture: 3x3 pooled only": run(Picture((9, 9, 2), 3, ()), R),
        "encoder: flat random net, all 256": np.array([enc(x) for x in R]),
        "encoder: flat random net, PCA 12": run(Squeeze(enc, 162, np.random.default_rng(1), 12, 250, "pca"), R),
        "encoder: flat random net, random 12": run(Squeeze(enc, 162, np.random.default_rng(1), 12, 250, "random"), R),
        "encoder: flat random net, sketch 12": run(Squeeze(enc, 162, np.random.default_rng(1), 12, 250, "sketch"), R),
        "encoder: random conv map, moments": run(lambda x: Picture(blank.shape)(conv(x) - blank), R),
        "sound: raw samples, 1 tick": E,
        "sound: raw samples, 2 ticks": np.c_[E, np.roll(E, 1, axis=0)],
        "sound: mean |sample| per mic": np.abs(E.reshape(len(E), 4, 16)).mean(2),
        "sound: 1-tick log spectrum per mic, 8 bins": run(Hearing((4, 16), 16, 8, False), E),
        "sound: octaves, per mic": run(Hearing((4, 16), 32, 0, False), E),
        "sound: octaves, relative (default)": run(Hearing((4, 16)), E),
        "sound: 8 log bands, relative": run(Hearing((4, 16), 32, 8, True), E),
        "sound: octaves, 4-tick window, relative": run(Hearing((4, 16), 64, 0, True), E),
    }
    for name, X in cands.items():
        rows.setdefault(name, []).append((X.shape[1], r2(X, T)))
print(f"{'features':44s} {'n':>4s}  target x   y   decoy x   y   valence")
for name, v in rows.items():
    a = np.mean([r for _, r in v], axis=0)
    print(f"{name:44s} {v[0][0]:4d}   {a[0]:+.2f} {a[1]:+.2f}    {a[2]:+.2f} {a[3]:+.2f}    {a[4]:+.2f}")
