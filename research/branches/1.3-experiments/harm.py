"""Does the reflex act at all in bodies that need no reflex? python harm.py life seed scale [opts]"""
import sys
import numpy as np
from ast import literal_eval
from lab.life import live
from lab.suite import LIVES
from lab.brains.reflex import Reflex
life_name, seed, scale = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
opts = {k: literal_eval(v) for k, _, v in (o.partition("=") for o in filter(None, (sys.argv[4] if len(sys.argv) > 4 else "").split(",")))}
b = Reflex(seed, **opts)
first = {}
def watch(t, w, s, a, v):
    if b.acted and "acted" not in first:
        first["acted"] = t
    if b.falls and "fall" not in first:
        first["fall"] = t
rec = live(LIVES[life_name].scaled(scale), seed, b, watch=watch)
st = b.stats()
print(f"{life_name} seed {seed}: valence {np.mean(rec.valence):+.4f} acted {b.acted} ticks (first {first.get('acted')}) falls {b.falls} (first {first.get('fall')}) "
      f"engaged {b.engaged_ticks} letgo {b.letgo} model {b.model is not None} needed {b.needed} posture {None if b.posture is None else len(b.posture)} error {rec.error}")
