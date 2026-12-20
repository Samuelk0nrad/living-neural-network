"""How well can the target's offset from the puck be read off what a front end hands on?

For one recorded stretch of `scene` (collect.py), every front end below turns each picture
into a few numbers. Front ends that choose or combine feature maps do so from the first
`learn` share of the record, using only the pictures and the valence (what a brain has).
Then a straight-line ridge fit from the front end's numbers to the true target offset is
fitted on the next stretch and tested on the last one (R^2 per axis, mean of x and y).
The same for the twin's offset (where there is a twin, the decoy is the twin), to see
whether a front end follows the target or anything that looks like it.

    PYTHONPATH=. uv run python research/branches/1.2.1-experiments/probe.py DATA.npz [weights] [depths]
"""

import sys
import time

import numpy as np

from lab.brains.eyes import SqueezeNet
from lab.brains.senses import Picture

path = sys.argv[1]
weights = sys.argv[2] if len(sys.argv) > 2 else "pretrained"
depths = sys.argv[3].split(",") if len(sys.argv) > 3 else ["conv1", "fire2", "fire3", "fire5"]
d = np.load(path)
frames = d["frames"]
target, decoy, valence = d["target"], d["others"][:, 0], d["valence"]
n = len(frames)
pos = d["pos"]
POS = np.hstack([pos, pos**2, pos**3, pos[:, :1] * pos[:, 1:], np.abs(pos)])  # a rich basis of the puck's position
learn_end, fit_end = n // 2, (3 * n) // 4
L, F, T = slice(0, learn_end), slice(learn_end, fit_end), slice(fit_end, n)
net = SqueezeNet(weights, rng=np.random.default_rng(12345), depth=max(depths, key=SqueezeNet(depth="fire5").order.index))


def fit_r2(x, truth):
    """Ridge fit on F, R^2 on T, per axis."""
    x = np.asarray(x, float)
    mu, sd = x[F].mean(0), x[F].std(0) + 1e-9
    x = np.hstack([(x - mu) / sd, np.ones((len(x), 1))])
    a = np.linalg.solve(x[F].T @ x[F] + 1.0 * np.eye(x.shape[1]), x[F].T @ truth[F])
    res = ((truth[T] - x[T] @ a) ** 2).sum(0) / ((truth[T] - truth[T].mean(0)) ** 2).sum(0)
    return 1 - res


def r2(feats, truth):
    """The share of the offset that the puck's own position does not explain and the features do.

    The picture is centred on the puck, so the table's edges in it say where the puck is, and
    the puck's position alone explains part of any offset. Every front end is given a basis of
    the true position for free; what counts is what its features add:
    (R^2(features + position) - R^2(position)) / (1 - R^2(position)), mean of x and y."""
    base = fit_r2(POS, truth)
    both = fit_r2(np.hstack([np.asarray(feats, float), POS]), truth)
    return float(np.mean((both - base) / (1 - base)))


def show(name, feats):
    print(f"  {name:48s} n={np.shape(feats)[1]:5d}  target {r2(feats, target):+.2f}  decoy {r2(feats, decoy):+.2f}", flush=True)


def pool(m, g):
    h = m.shape[0]
    edges = np.linspace(0, h, g + 1).astype(int)
    return np.stack([np.stack([m[edges[i]:edges[i + 1], edges[j]:edges[j + 1]].mean((0, 1)) for j in range(g)]) for i in range(g)])


t0 = time.time()
pics = frames.astype(np.float32) / 255.0
print(path, weights, n, "frames; R^2 of the position basis alone: target", np.round(fit_r2(POS, target), 2), "decoy", np.round(fit_r2(POS, decoy), 2))
raw_pic = Picture((128, 128, 3))
show("formula: moments of R, G, B (senses)", [raw_pic(p) for p in pics])

# Pass 1: per depth, per channel moments of the map and the map pooled to a 5 x 5 grid.
G = 5
blank = net.forward(np.zeros((128, 128, 3), np.float32))
mom, grid, maps_shape = {k: [] for k in depths}, {k: [] for k in depths}, {}
for p in pics:
    out = net.forward(p)
    for k in depths:
        m = out[k]
        maps_shape[k] = m.shape
        grid[k].append(pool(m, G).astype(np.float32))
        mom[k].append(Picture(m.shape)(np.maximum(m - blank[k], 0)).astype(np.float32))
print(f"  pass 1: {time.time() - t0:.0f} s", flush=True)

templates = {}
for k in depths:
    gk = np.array(grid[k])  # (n, G, G, C)
    C = gk.shape[-1]
    mk = np.array(mom[k])
    lay = Picture(maps_shape[k]).layout
    show(f"{k}: moments of every map (upper bound)", mk)
    # L48, first direction: the maps whose "where" length predicts valence best on the learn stretch
    where = np.array([i for i, (c, kind) in enumerate(lay) if kind == "where"]).reshape(-1, C)  # (4, C): centre y, x, top y, x
    length = np.sqrt((mk[:, where[:2]] ** 2).sum(1))  # (n, C) distance of each map's centre from the middle
    corr = np.array([np.corrcoef(length[L, c], valence[L])[0, 1] if length[L, c].std() > 0 else 0 for c in range(C)])
    best = np.argsort(corr)[:4]  # most negative: far from the middle = bad
    pick = np.concatenate([where[:, best].ravel()])
    show(f"{k}: 'where' of the 4 maps whose length predicts valence", mk[:, pick])
    # Valence regression on the pooled grid, then a rank-1 split into place x channel
    x = gk[L].reshape(learn_end, -1)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xs = (x - mu) / sd
    v = valence[L] - valence[L].mean()
    for lam in (10.0, 100.0, 1000.0):
        a = np.linalg.solve(xs.T @ xs + lam * np.eye(xs.shape[1]), xs.T @ v) / sd
        A = a.reshape(G * G, C)
        u, s, vt = np.linalg.svd(A, full_matrices=False)
        place, w = u[:, 0], vt[0]
        if place[np.argmax(np.abs(place))] < 0:
            place, w = -place, -w
        templates[(k, f"grid lam={lam:g}")] = (w, place.reshape(G, G))
    # The middle cell only: what is under the puck when it feels good
    cx = gk[L, G // 2, G // 2]
    mu, sd = cx.mean(0), cx.std(0) + 1e-6
    xs = (cx - mu) / sd
    for lam in (10.0, 100.0):
        a = np.linalg.solve(xs.T @ xs + lam * np.eye(C), xs.T @ v) / sd
        templates[(k, f"middle lam={lam:g}")] = (a, None)

# Pass 2: one combined map per template: s = w . F, normalised on the learn stretch, then moments.
for (k, how), (w, place) in templates.items():
    s_all = []
    for p in pics:
        s_all.append(net.forward(p)[k] @ w)
    s_all = np.array(s_all)
    m, sd = s_all[L].mean(), s_all[L].std()
    z = (s_all - m) / sd
    pic = Picture(z.shape[1:] + (1,))
    feats = [pic(np.maximum(zz, 0)[:, :, None]) for zz in z]
    if place is not None:
        print(f"  {k} {how}: place weights (rows y) =\n" + np.array2string(place, precision=2, suppress_small=True))
    show(f"{k}: one learned map, {how}", feats)
    sel = [0, 1, 4, 5]  # just where: centre y, x, top y, x? (layout: mass, peak, cy, cx, spread, ty, tx)
    show(f"{k}: one learned map, {how}, top only", np.array(feats)[:, 5:7])
print(f"done in {time.time() - t0:.0f} s")
