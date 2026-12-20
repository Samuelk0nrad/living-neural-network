"""The eye alone, on recorded pictures (collect.py): does what it hands on hold the target's offset?

The eye learns from the first half of the record (pictures and valence only, as in a life:
every recorded picture counts as one tick of learning), then describes the rest. On the
third quarter a straight-line fit maps its numbers to the true offset, tested on the last
quarter. Reported: the share of the offset that the puck's own position does not explain
and the eye's numbers do (see probe.py), for the target and for the first other thing
(the twin, in a twin record). Compared: the formula front end of `senses`, and the eye
with pretrained weights, random weights and no network (the picture's own colours,
averaged to a 32 x 32 grid). `eyes=weights:depth,...` names the eyes to compare.

    PYTHONPATH=. uv run python research/branches/1.2.1-experiments/probe_eye.py DATA.npz [options as key=value]
"""

import sys

import numpy as np

from lab.brains.eyes import Eye
from lab.brains.senses import Picture

path = sys.argv[1]
options = dict(a.split("=") for a in sys.argv[2:])
d = np.load(path)
frames, target, decoy, valence, pos = d["frames"], d["target"], d["others"][:, 0], d["valence"], d["pos"]
n = len(frames)
learn_end, fit_end = n // 2, (3 * n) // 4
F, T = slice(learn_end, fit_end), slice(fit_end, n)
POS = np.hstack([pos, pos**2, pos**3, pos[:, :1] * pos[:, 1:], np.abs(pos)])


def fit_r2(x, truth):
    x = np.asarray(x, float)
    mu, sd = x[F].mean(0), x[F].std(0) + 1e-9
    x = np.hstack([(x - mu) / sd, np.ones((len(x), 1))])
    a = np.linalg.solve(x[F].T @ x[F] + 1.0 * np.eye(x.shape[1]), x[F].T @ truth[F])
    res = ((truth[T] - x[T] @ a) ** 2).sum(0) / ((truth[T] - truth[T].mean(0)) ** 2).sum(0)
    return 1 - res


def r2(feats, truth):
    base = fit_r2(POS, truth)
    both = fit_r2(np.hstack([np.asarray(feats, float), POS]), truth)
    return float(np.mean((both - base) / (1 - base)))


def show(name, feats):
    feats = np.asarray(feats)
    print(f"  {name:44s} n={feats.shape[1]:3d}  target {r2(feats, target):+.2f}  other {r2(feats, decoy):+.2f}", flush=True)


pics = frames.astype(np.float32) / 255.0
print(path, options)
raw = Picture((128, 128, 3))
f = np.array([raw(p) for p in pics])
show("formula (senses), all", f)
where = [i for i, (c, k) in enumerate(raw.layout) if k == "where"]
show("formula (senses), the three 'where' ports", f[:, where])
configs = options.pop("eyes", "pretrained:fire3,random:fire3,pretrained:pixels").split(",")
kw = {"block": 50, "sure": 0.0, "keep": 1}  # the record holds every 5th tick: 50 pictures = 250 ticks
for k, v in options.items():
    kw[k] = v == "True" if v in ("True", "False") else float(v) if "." in v else int(v)
if learn_end < 2 * kw["block"] or learn_end % kw["block"]:
    raise ValueError("the training half must contain at least two whole blocks, with no partial block")
for config in configs:
    weights, depth = config.split(":")
    eye = Eye((128, 128, 3), np.random.default_rng(7), weights=weights, depth=depth, learn=learn_end, **kw)
    out = []
    for i, p in enumerate(pics):
        if i < learn_end:
            e = eye.see(p.ravel(), valence[i])
        else:
            # A still-closed eye remains silent. Never teach it from the test set.
            e = eye.see(p.ravel(), 0.0) if eye.ready else None
        out.append(np.zeros(eye.size) if e is None else e)
    out = np.array(out)
    print(f"  {config}: chosen cell {eye.chosen} after {eye.n} pictures, fit by cell\n" + np.array2string(eye.fits.reshape(eye.cells, eye.cells), precision=2))
    show(f"eye {config}, all", out)
    show(f"eye {config}, top only", out[:, 5:7])
    show(f"eye {config}, centre only", out[:, 2:4])
