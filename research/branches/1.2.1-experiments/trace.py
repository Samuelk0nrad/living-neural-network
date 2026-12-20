"""Run one camera life with a brain and watch what the eye hands on (for measuring only).

Prints, per minute: mean valence, the share of ticks at a wall, and, once the eye is open,
how well the eye's "top" (its brightest spot) follows the target's and the twin's offset
(correlation per axis; the picture's +-1 is +-2.6 units).

    PYTHONPATH=. uv run python research/branches/1.2.1-experiments/trace.py "eyes:learn=3000" look SEED MINUTES
"""

import sys
import time

import numpy as np

from lab.brains import load
from lab.life import Life, Phase, live

spec, life_name, seed, minutes = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
brain = load(spec)(seed)
life = Life(life_name, (Phase("scene", minutes, {"twin": life_name == "look_twin"}),))
rows = []


def watch(tick, world, senses, actions, valence):
    eye = next(iter(brain.eyes.values()), None) if hasattr(brain, "eyes") else None
    top = None
    if eye is not None and eye.ready and getattr(eye, "last", None) is not None:
        top = eye.last
    off = world.body.target - world.body.pos
    twin = world.others[0] - world.body.pos
    wall = float(np.max(np.abs(world.body.pos)) >= 1.49)
    rows.append((tick, valence, wall, off[0], off[1], twin[0], twin[1], *(top if top is not None else (np.nan,) * 7)))


t0 = time.time()
rec = live(life, seed, brain=brain, watch=watch)
if rec.error or rec.faults:
    raise RuntimeError(rec.error or f"{rec.faults} bad commands")
r = np.array(rows)
# watch() sees the world after the command. The brain described the picture
# available before that command, one tick earlier.
r[1:, 3:7] = r[:-1, 3:7].copy()
r[0, 7:] = np.nan
per = int(60 / 0.02)
print(spec, life_name, "seed", seed, f"{(time.time() - t0) / len(r) * 1000:.1f} ms/tick", brain.stats())
for m in range(int(np.ceil(len(r) / per))):
    b = r[m * per:(m + 1) * per]
    line = f"  min {m:2d}: valence {b[:, 1].mean():+.2f}  wall {b[:, 2].mean():.2f}"
    ok = ~np.isnan(b[:, 7])
    if ok.sum() > 100:
        # layout of the eye's numbers: mass, peak, centre y, centre x, spread, top y, top x
        ty, tx = b[ok, 12], b[ok, 13]
        def c(a, t):
            return np.corrcoef(a, t)[0, 1] if a.std() > 0 and t.std() > 0 else 0
        line += f"  top~target x {c(tx, b[ok, 3]):+.2f} y {c(ty, b[ok, 4]):+.2f}   top~twin x {c(tx, b[ok, 5]):+.2f} y {c(ty, b[ok, 6]):+.2f}  peak {b[ok, 8].mean():.1f}"
    print(line, flush=True)
