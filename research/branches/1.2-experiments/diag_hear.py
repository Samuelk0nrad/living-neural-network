"""One hear life with a spec: per 10 s, mean valence, share of time at a wall, mean distance."""
import sys
import numpy as np
from lab.suite import LIVES
from lab.life import live
from lab.brains import load
spec, minutes, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
life_name = sys.argv[4] if len(sys.argv) > 4 else "hear"
life = LIVES[life_name].scaled(minutes / 20)
log = []
def watch(tick, world, senses, actions, valence):
    log.append((valence, float(np.any(np.abs(world.pos) >= 1.5)), np.linalg.norm(world.target - world.pos)))
rec = live(life, seed, brain=load(spec)(seed), watch=watch)
a = np.array(log)
B = int(sys.argv[5]) if len(sys.argv) > 5 else 500
print(spec, "seed", seed, rec.error[-300:])
for i in range(0, len(a), B):
    s = a[i:i+B]
    print(f"{i*0.02:6.0f}s  valence {s[:,0].mean():+.2f}  wall {s[:,1].mean():.2f}  dist {s[:,2].mean():.2f}")
print("overall", a[:,0].mean(), "wall", a[:,1].mean())
