"""Record pictures of the world `scene` with the truth beside them (for measuring only).

The puck is driven by a mixture of the expert and smooth random thrust: every 10 s the
share of the expert is drawn anew from {0, 0.3, 1}, so the record holds stretches on the
target, near it and far from it. With `random`, only the smooth random thrust drives. Every `every`-th tick is kept: the picture as 8-bit
values, the target's and the other things' offsets from the puck, the puck's position and velocity,
the valence.

    PYTHONPATH=. uv run python research/branches/1.2.1-experiments/collect.py OUT.npz SEED MINUTES [twin] [every] [random]
"""

import sys

import numpy as np

from lab.worlds import WORLDS

out, seed, minutes = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
twin = len(sys.argv) > 4 and sys.argv[4] == "twin"
every = int(sys.argv[5]) if len(sys.argv) > 5 else 5
shares = [0.0] if len(sys.argv) > 6 and sys.argv[6] == "random" else [0.0, 0.3, 1.0]  # "random": no expert at all

world = WORLDS["scene"](seed=seed, twin=twin)
rng = np.random.default_rng([seed, 999])
noise = np.zeros(2)
share = 0.0
frames, target, others, vel, val, ticks, pos = [], [], [], [], [], [], []
n = round(minutes * 60 / 0.02)
for t in range(n):
    if t % 500 == 0:
        share = rng.choice(shares)
    noise += -noise * 0.02 / 0.3 + np.sqrt(2 * 0.02 / 0.3) * 0.6 * rng.standard_normal(2)
    expert = world.expert()
    actions = {k: np.clip(share * v + (1 - share) * noise[: len(v)] + 0.15 * noise[: len(v)], -1, 1) for k, v in expert.items()}
    valence = world.step(actions)
    if t % every == 0:
        senses = world.sense()
        frames.append(np.round(senses["picture"].reshape(world.pixels, world.pixels, 3) * 255).astype(np.uint8))
        target.append(world.body.target - world.body.pos)
        others.append(world.others - world.body.pos)
        vel.append(world.body.vel.copy())
        pos.append(world.body.pos.copy())
        val.append(valence)
        ticks.append(t)
np.savez_compressed(out, frames=np.array(frames), target=np.array(target), others=np.array(others), vel=np.array(vel), pos=np.array(pos),
                    valence=np.array(val), ticks=np.array(ticks), looks=str(world.looks))
print(out, len(frames), "frames; mean valence", np.mean(val))
