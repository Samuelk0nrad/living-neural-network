"""Cost per tick of several brains, alternating on the same life, in process CPU time.

Run it alone on an idle machine, from the repository root:
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.1-experiments/cost.py LIFE SCALE SPEC [SPEC ...]
e.g. `... cost.py arm 0.1 planner steady` (each brain runs twice, in turn, seed 0).
The time includes the world's own simulation, which is the same for every brain.
"""
import os
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import make  # noqa: E402

from lab.life import live  # noqa: E402
from lab.suite import LIVES  # noqa: E402

life_name, scale = sys.argv[1], float(sys.argv[2])
specs = sys.argv[3:]
life = LIVES[life_name].scaled(scale)
res = {s: [] for s in specs}
for rep in range(2):
    for s in specs:
        b = make(s)(0)
        t = time.process_time()
        r = live(life, 0, brain=b)
        res[s].append((time.process_time() - t) / len(r.valence) * 1e3)
for s, v in res.items():
    print(f"{life_name:10s} {s:30s} " + " ".join(f"{x:.2f}" for x in v) + " ms/tick", flush=True)
