"""Trace a tracker-family life every 5 s: valence, time at a wall, run-and-tumble state, command size.

From the repository root:
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.1-experiments/trace_tumble.py SPEC LIFE SCALE SEED
e.g. `... trace_tumble.py steady:tumble=True,patience=25,rest=0.0 motor_flip 0.3 1` shows Fable's
original rule holding the puck in the flat region after the second flip (minute 6 of that
life), and `... steady:tumble=True motor_flip 0.3 1` the final rule.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import make  # noqa: E402

from lab.life import live  # noqa: E402
from lab.suite import LIVES  # noqa: E402

spec, life_name, scale, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
brain = make(spec)(seed)
rows = []


def watch(tick, world, senses, actions, valence):
    wall = bool(np.any(np.abs(world.pos) >= 1.5 - 1e-9)) if hasattr(world, "pos") else False
    rows.append((valence, wall, getattr(brain, "running", False), getattr(brain, "trend", 0.0),
                 float(np.abs(brain.last_u).mean()) if len(brain.last_u) else 0.0))


live(LIVES[life_name].scaled(scale), seed, brain=brain, watch=watch)
a = np.array(rows, dtype=float)
step = 250  # ticks = 5 s
for i in range(0, len(a), step):
    b = a[i : i + step]
    print(f"t={i / 50:6.0f}s valence {b[:, 0].mean():+.2f}  at wall {b[:, 1].mean():.2f}  running {b[:, 2].mean():.2f}"
          f"  trend {b[:, 3].mean():+.3f}  |u| {b[:, 4].mean():.2f}")
