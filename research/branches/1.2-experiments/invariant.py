"""senses over planner == planner in a vector-only body (tracker), same seed."""
import sys
import numpy as np
from lab.suite import LIVES
from lab.life import live
from lab.brains import load

scale = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
inner = sys.argv[2] if len(sys.argv) > 2 else "planner"
for life_name in ["tracker", "junk", "plug_sensor"]:
    life = LIVES[life_name].scaled(scale)
    for seed in (0, 1):
        a = live(life, seed, brain=load(inner)(seed))
        b = live(life, seed, brain=load(f"senses:inner='{inner}'")(seed))
        same = np.array_equal(a.valence, b.valence)
        print(life_name, seed, len(a.valence), "identical" if same else f"DIFFERENT max {np.abs(a.valence-b.valence).max()}", a.error[-200:], b.error[-200:])
