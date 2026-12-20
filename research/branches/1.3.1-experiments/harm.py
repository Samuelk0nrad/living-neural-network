"""Does the layer act in bodies that need no reflex, and do its motor trials stop? (measurement only)

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.3.1-experiments/harm.py \
        <life> <seed> <scale> [layer, default reflex2] [layer options]

Adapted from ../1.3-experiments/harm.py. Prints the mean valence, how many ticks the layer sent
something else than the inner brain, the falls it saw, whether a pose and a model were found, and
the number of its own motor-trial ticks after each fifth of the life (it should stop growing
early in a body whose rescues do not lead to a pose or a model).
"""
import sys
from ast import literal_eval
from importlib import import_module

import numpy as np

from lab.life import live
from lab.suite import LIVES

life_name, seed, scale = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
layer = sys.argv[4] if len(sys.argv) > 4 else "reflex2"
opts = {k: literal_eval(v) for k, _, v in (o.partition("=") for o in filter(None, (sys.argv[5] if len(sys.argv) > 5 else "").split(",")))}
b = import_module(f"lab.brains.{layer}").BRAIN(seed, **opts)
life = LIVES[life_name].scaled(scale)
total = sum(round(p.minutes * 60 / 0.02) for p in life.phases)
marks, first = [], {}


def watch(t, w, s, a, v):
    if b.acted and "acted" not in first:
        first["acted"] = t
    if b.falls and "fall" not in first:
        first["fall"] = t
    if (t + 1) % max(1, total // 5) == 0:
        trials = getattr(b, "trials", None)
        marks.append(trials if trials is not None else b.stats().get("reflex_trials"))


rec = live(life, seed, b, watch=watch)
if rec.error or rec.faults:
    raise RuntimeError(rec.error or f"{rec.faults} command faults")
st = b.stats()
print(f"{life_name} seed {seed} scale {scale} {layer}: valence {np.mean(rec.valence):+.4f} acted {b.acted} ticks (first {first.get('acted')}) "
      f"falls {b.falls} (first {first.get('fall')}) engaged {b.engaged_ticks} letgo {b.letgo} model {b.model is not None} "
      f"posture {None if b.posture is None else len(b.posture)} trials stopped {st.get('reflex_trials_stopped', 0)} error {rec.error}")
print(f"  motor-trial ticks after each fifth of the life: {marks}")
print(f"  last trial tick (one-based): {st.get('reflex_last_trial_tick', 'unavailable')} of {total}")
