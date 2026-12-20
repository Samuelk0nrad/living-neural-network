"""CPU ms per tick (process time), brains alternated, repeated; whole life incl. the body, and the brain's step alone."""
import sys, time
import numpy as np
from lab.suite import LIVES
from lab.life import live
from lab.brains import load
life_name, seconds, reps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
specs = sys.argv[4].split(";")
life = LIVES[life_name]
life = life.scaled(seconds / 60 / sum(p.minutes for p in life.phases))
res = {s: ([], []) for s in specs}
for r in range(reps):
    for spec in specs:
        brain = load(spec)(r)
        inner_step = brain.step
        spent = [0.0]
        def timed(senses, valence, dt, f=inner_step):
            t = time.process_time(); out = f(senses, valence, dt); spent[0] += time.process_time() - t; return out
        brain.step = timed
        t0 = time.process_time()
        rec = live(life, r, brain=brain)
        n = len(rec.valence)
        res[spec][0].append(1000 * (time.process_time() - t0) / n); res[spec][1].append(1000 * spent[0] / n)
for spec in specs:
    a, b = res[spec]
    print(f"{life_name:8s} {spec:10s} whole tick {np.median(a):6.2f} ms (runs {' '.join(f'{x:.2f}' for x in a)})   brain step {np.median(b):6.2f} ms", flush=True)
