"""The plain planner on a life, for comparison with harm.py: python plainharm.py life seed scale"""
import sys
import numpy as np
from lab.life import live
from lab.suite import LIVES
from lab.brains import load
life_name, seed, scale = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
rec = live(LIVES[life_name].scaled(scale), seed, load("planner")(seed))
print(f"planner {life_name} seed {seed}: valence {np.mean(rec.valence):+.4f} error {rec.error}")
