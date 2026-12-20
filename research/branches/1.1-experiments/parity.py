"""Check that the final steady.py computes exactly what the snapshot v7 computed with one-way muscles
on (so that runs on `@v7:oneway=True` stand for the final file, and `@v7` for the core), and that
steady with every repair off is the planner up to rounding ("same until" a few hundred ticks).

PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.1-experiments/parity.py
"""
import sys, numpy as np
import os
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import make
from lab.life import live
from lab.suite import LIVES
first = lambda x, y: int(np.argmax(np.abs(x - y) > 1e-12)) if np.any(np.abs(x - y) > 1e-12) else len(x)
pairs = [("steady", "@v7:oneway=True"), ("steady:oneway=False", "@v7"),
         ("steady:tumble=True", "@v7:oneway=True,tumble=True,patience=250"), ("steady:ports=False", "@v7:oneway=True,ports=''"),
         ("steady:shape='hinge',ports=False,clip=False,ridge=0.0,p0_valence=10.0,lam_valence=0.999,clean=False,floor=0.0,tidy=False,oneway=False", "planner")]
for a_spec, b_spec in pairs:
    for life_name, scale, seed in [("blink", 0.05, 1), ("plug_motor", 0.03, 0), ("arm", 0.02, 2)]:
        life = LIVES[life_name].scaled(scale)
        a = live(life, seed, brain=make(a_spec)(seed)); b = live(life, seed, brain=make(b_spec)(seed))
        print(f"{a_spec[:30]:30s} vs {b_spec[:30]:30s} {life_name:10s} same until {first(a.valence, b.valence)} of {len(a.valence)}", a.error[-200:], flush=True)
