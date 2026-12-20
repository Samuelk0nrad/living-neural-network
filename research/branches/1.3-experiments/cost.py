"""What does the layer cost per tick? python cost.py life seed scale
Times the whole brain step and the inner brain's step inside it; the layer's own cost is the difference."""
import sys, time
import numpy as np
from lab.life import live
from lab.suite import LIVES
from lab.brains.reflex import Reflex
from lab.brains import load

life_name, seed, scale = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
life = LIVES[life_name].scaled(scale)

b = Reflex(seed)
inner_t, outer_t = [], []
orig_inner, orig_outer = b.inner.step, b.step
def inner_step(*a):
    t0 = time.perf_counter(); r = orig_inner(*a); inner_t.append(time.perf_counter() - t0); return r
def outer_step(*a):
    t0 = time.perf_counter(); r = orig_outer(*a); outer_t.append(time.perf_counter() - t0); return r
b.inner.step = inner_step
b.step = outer_step
start = time.perf_counter()
rec = live(life, seed, b)
wall = time.perf_counter() - start
o, i = np.array(outer_t) * 1000, np.array(inner_t) * 1000
own = o - i
print(f"reflex on {life_name} seed {seed} scale {scale}: {len(o)} ticks, wall {wall / len(o) * 1000:.3f} ms/tick")
print(f"  brain step (layer + planner): mean {o.mean():.3f} ms, layer alone: mean {own.mean():.3f} ms, median {np.median(own):.3f}, "
      f"99th percentile {np.percentile(own, 99):.3f}, max {own.max():.1f} ms; planner inside: mean {i.mean():.3f} ms")

p = load("planner")(seed)
pt = []
orig_p = p.step
def p_step(*a):
    t0 = time.perf_counter(); r = orig_p(*a); pt.append(time.perf_counter() - t0); return r
p.step = p_step
start = time.perf_counter()
live(life, seed, p)
wall = time.perf_counter() - start
pt = np.array(pt) * 1000
print(f"plain planner on {life_name} seed {seed}: wall {wall / len(pt) * 1000:.3f} ms/tick, brain step mean {pt.mean():.3f} ms")
