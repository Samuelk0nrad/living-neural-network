"""Record pictures of a camera life lived by a brain, with the truth beside them (measuring only).

Like collect.py, but the puck is driven by a brain through the bench's own `live` (with the
wiring's scrambling): e.g. `"eyes:learn=1000000000"`, a steady that never gets its eye, to see
what an eye has to learn from while the brain behind it is blind.

    PYTHONPATH=. uv run python research/branches/1.2.1-experiments/collect_life.py OUT.npz BRAIN LIFE SEED MINUTES [every]
"""

import sys

import numpy as np

from lab.brains import load
from lab.life import Life, Phase, live

out, spec, life_name, seed, minutes = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
every = int(sys.argv[6]) if len(sys.argv) > 6 else 5
rec = {k: [] for k in ("frames", "target", "others", "vel", "pos", "valence", "ticks")}


def watch(tick, world, senses, actions, valence):
    if tick % every:
        return
    rec["frames"].append(np.round(senses["picture"].reshape(world.pixels, world.pixels, 3) * 255).astype(np.uint8))
    rec["target"].append(world.body.target - world.body.pos)
    rec["others"].append(world.others - world.body.pos)
    rec["vel"].append(world.body.vel.copy())
    rec["pos"].append(world.body.pos.copy())
    rec["valence"].append(valence)
    rec["ticks"].append(tick)


life = Life(life_name, (Phase("scene", minutes, {"twin": life_name == "look_twin"}),))
r = live(life, seed, brain=load(spec)(seed), watch=watch)
if r.error or r.faults:
    raise RuntimeError(r.error or f"{r.faults} bad commands")
np.savez_compressed(out, **{k: np.array(v) for k, v in rec.items()})
wall = np.mean(np.max(np.abs(np.array(rec["pos"])), axis=1) >= 1.49)
print(out, len(rec["frames"]), "frames; mean valence", np.mean(rec["valence"]), "at a wall", wall)
