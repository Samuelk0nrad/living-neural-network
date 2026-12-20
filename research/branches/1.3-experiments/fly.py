"""Measure flight directly: python fly.py <brain spec> <course> <minutes> <seed> [every_minutes]"""
import sys, time, json
import numpy as np
from lab.life import live, Life, Phase
from lab.brains import load

spec, course, minutes, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
every = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
events = tuple((float(e.split("@")[1]), e.split("@")[0]) for e in sys.argv[6].split(",")) if len(sys.argv) > 6 else ()
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from ast import literal_eval
import inners
def make(spec, seed):
    """'outer+inner' builds a layer around a test brain from inners.py (still, wander:sigma=0.3)."""
    if "+" not in spec:
        return load(spec)(seed)
    outer, inner = spec.split("+", 1)
    name, _, opts = inner.partition(":")
    kw = {k: literal_eval(v) for k, _, v in (o.partition("=") for o in filter(None, opts.split(",")))}
    cls = {"still": inners.Still, "wander": inners.Wander}.get(name)
    inner_brain = cls(seed, **kw) if cls else load(inner)(seed)
    module, _, oopts = outer.partition(":")
    okw = {k: literal_eval(v) if k != "drop" else v for k, _, v in (o.partition("=") for o in filter(None, oopts.split(",")))}
    from importlib import import_module
    if module == "drop":
        import diagpost
        return diagpost.Drop(seed=seed, inner=inner_brain, **okw)
    return import_module(f"lab.brains.{module}").BRAIN(seed=seed, inner=inner_brain, **okw)
brain = make(spec, seed)
rows = []
statlog = []
crashlog = []
prevc = [0]
def watch(t, w, s, a, v):
    tilt = np.degrees(np.arccos(np.clip(w.rot[2, 2], -1, 1)))
    rows.append((w.down > 0, w.crashes, w.reached, w.pos[2], np.linalg.norm(w.vel), tilt,
                 np.linalg.norm(w.omega), v, np.linalg.norm(w.target - w.pos)))
    if w.crashes > prevc[0]:
        prevc[0] = w.crashes
        p = w.pos
        where = "floor" if p[2] < 0.25 else "ceiling" if p[2] > 3.75 else "wall" if max(abs(p[0]), abs(p[1])) > 4.75 else "obstacle"
        crashlog.append((t, where, tilt, float(np.linalg.norm(w.vel_before)) if hasattr(w, "vel_before") else 0.0, bool(getattr(brain, "engaged", False))))
    w.vel_before = w.vel.copy()
    if (t + 1) % int(every * 3000) == 0:
        statlog.append({k: round(float(x), 4) for k, x in brain.stats().items()})
start = time.perf_counter()
rec = live(Life("fly", (Phase("quad", minutes, {"course": course}, events),)), seed, brain, watch=watch)
secs = time.perf_counter() - start
if rec.error:
    print(rec.error)
z = np.array(rows, dtype=float)
n = len(z)
per = int(every * 3000)
print(f"{spec} {course} seed {seed}: {minutes} min, {secs / n * 1000:.2f} ms/tick, crashes {int(z[-1,1])}, reached {int(z[-1,2])}, mean valence {z[:,7].mean():+.3f}")
# first 30 s of continuous flight
air = ~z[:, 0].astype(bool)
run, first30 = 0, None
for i, a in enumerate(air):
    run = run + 1 if a else 0
    if run >= 1500 and first30 is None:
        first30 = (i - 1499) * 0.02
print(f"  first 30 s flight starts at {first30}")
print("  min  air%  crash  reach  valence  speed  tilt  spin  height  dist")
for k in range(0, n, per):
    seg = z[k:k + per]
    a = ~seg[:, 0].astype(bool)
    c0 = z[k - 1, 1] if k else 0
    r0 = z[k - 1, 2] if k else 0
    fl = seg[a] if a.any() else seg
    print(f"  {k/3000:4.1f} {100*a.mean():5.1f} {seg[-1,1]-c0:5.0f} {seg[-1,2]-r0:5.0f}  {seg[:,7].mean():+.3f}  {fl[:,4].mean():.3f} {fl[:,5].mean():5.1f} {fl[:,6].mean():.3f}  {fl[:,3].mean():.2f}  {fl[:,8].mean():.2f}")
half = n // 2
print(f"  last half: air {100*air[half:].mean():.1f}%, crashes/min {(z[-1,1]-z[half,1])/(minutes/2):.2f}, valence {z[half:,7].mean():+.3f}")
if crashlog:
    from collections import Counter
    c = Counter((x[1], x[4]) for x in crashlog)
    print("  crashes by place and engaged:", dict(c))
    late = [x for x in crashlog if x[0] >= n // 2]
    print("  last half crashes:", dict(Counter((x[1], x[4]) for x in late)), "mean tilt %.0f speed %.2f" % (np.mean([x[2] for x in late]) if late else 0, np.mean([x[3] for x in late]) if late else 0))
for i, s in enumerate(statlog):
    print(f"  stats {i * every + every:4.1f}:", " ".join(f"{k.replace('reflex_', '')}={v:.3g}" for k, v in s.items() if k.startswith("reflex_")))
