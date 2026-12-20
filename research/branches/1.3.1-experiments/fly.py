"""Measure flight directly: python fly.py <brain spec> <course> <minutes> <seed> [every_minutes] [events]\n\nCopied from ../1.3-experiments/fly.py; added: the speed toward the target, and the test brain `axis` (inners.AxisTumble)."""
import argparse
import sys, time
import numpy as np
from lab.life import live, Life, Phase
from lab.brains import load

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("spec")
parser.add_argument("course")
parser.add_argument("minutes", type=float)
parser.add_argument("seed", type=int)
parser.add_argument("every", type=float, nargs="?", default=1.0)
parser.add_argument("events", nargs="?", default="")
parser.add_argument("--audit", type=float, help="audit planner models over the first N minutes")
parser.add_argument("--requests", type=float, help="test requests on a copy after N minutes")
parser.add_argument("--coast", type=float, help="zero requests on a copy for N seconds after the flight")
parser.add_argument("--sustain", action="store_true", help="compare 4 s pushes with zero from the same state")
args = parser.parse_args()
spec, course, minutes, seed, every = args.spec, args.course, args.minutes, args.seed, args.every
events = tuple((float(e.split("@")[1]), e.split("@")[0]) for e in filter(None, args.events.split(",")))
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
    cls = {"still": inners.Still, "wander": inners.Wander, "axis": inners.AxisTumble, "oracle": inners.Oracle}.get(name)
    inner_brain = cls(seed, **kw) if cls else load(inner)(seed)
    module, _, oopts = outer.partition(":")
    okw = {k: literal_eval(v) if k != "drop" else v for k, _, v in (o.partition("=") for o in filter(None, oopts.split(",")))}
    from importlib import import_module
    if module == "drop":
        import diagpost
        return diagpost.Drop(seed=seed, inner=inner_brain, **okw)
    return import_module(f"lab.brains.{module}").BRAIN(seed=seed, inner=inner_brain, **okw)
brain = make(spec, seed)
if args.audit:
    from planner_diag import PlanAudit
    assert 0 < args.audit <= minutes and not events
    audit = PlanAudit(brain, seed, course)
if args.requests:
    from requests import measure
    assert 0 < args.requests <= minutes and not events and course == "open"
if args.coast:
    from requests import coast
    assert args.coast > 5 and not events and course == "open"
if args.sustain:
    from requests import sustain
    assert not events and course == "open"
ORACLE = getattr(brain, "inner", None) if isinstance(getattr(brain, "inner", None), inners.Oracle) else None
if ORACLE is not None:  # the instrument reads the world and the wiring; the layer does not
    from lab.life import Wiring
    from lab.worlds.quad import Quad
    wiring = Wiring(seed, "#0")
    ORACLE.layer, ORACLE.wires = brain, {p.name: wiring.plug(p) for p in Quad(seed=seed * 1000, course=course).ports()}
rows = []
asked = []  # the oracle's wanted body-frame velocity and the body-frame velocity a second later
statlog = []
crashlog = []
prevc = [0]
def watch(t, w, s, a, v):
    if args.audit and t < round(args.audit * 3000):
        audit.watch(t, w, s, a, v)
        if t + 1 == round(args.audit * 3000):
            audit.close()
            print(f"  planner audit over first {args.audit:g} min")
            audit.report()
    if args.requests and t + 1 == round(args.requests * 3000):
        measure(brain, w, v, seed, rounds=2, full=True)
    if args.coast and t + 1 == round(minutes * 3000):
        coast(brain, w, v, seed, seconds=args.coast)
    if args.sustain and t + 1 == round(minutes * 3000):
        sustain(brain, w, v, seed)
    if ORACLE is not None:
        if ORACLE.wanted is not None and w.down == 0:
            asked.append((ORACLE.wanted.copy(), w.rot.T @ w.vel))
        ORACLE.world = w
    tilt = np.degrees(np.arccos(np.clip(w.rot[2, 2], -1, 1)))
    rows.append((w.down > 0, w.crashes, w.reached, w.pos[2], np.linalg.norm(w.vel), tilt,
                 np.linalg.norm(w.omega), v, np.linalg.norm(w.target - w.pos),
                 float(w.vel @ (w.target - w.pos)) / max(float(np.linalg.norm(w.target - w.pos)), 1e-9),
                 bool(getattr(brain, "engaged", False)), w.target[2]))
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
if rec.error or rec.faults:
    raise RuntimeError(rec.error or f"{rec.faults} command faults")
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
print("  min  air%  crash  reach  valence  speed  tilt  spin  height  dist  toward")
for k in range(0, n, per):
    seg = z[k:k + per]
    a = ~seg[:, 0].astype(bool)
    c0 = z[k - 1, 1] if k else 0
    r0 = z[k - 1, 2] if k else 0
    fl = seg[a] if a.any() else seg
    print(f"  {k/3000:4.1f} {100*a.mean():5.1f} {seg[-1,1]-c0:5.0f} {seg[-1,2]-r0:5.0f}  {seg[:,7].mean():+.3f}  {fl[:,4].mean():.3f} {fl[:,5].mean():5.1f} {fl[:,6].mean():.3f}  {fl[:,3].mean():.2f}  {fl[:,8].mean():.2f}  {fl[:,9].mean():+.3f}")
half = n // 2
print(f"  last half: air {100*air[half:].mean():.1f}%, crashes/min {(z[-1,1]-z[half-1,1])/(minutes/2):.2f}, valence {z[half:,7].mean():+.3f}")
held = air & z[:, 10].astype(bool)
print(f"  speed toward the target while held and in the air: all {z[held, 9].mean() if held.any() else 0:+.3f} m/s, last half {z[half:][held[half:], 9].mean() if held[half:].any() else 0:+.3f} m/s; balls reached last half {int(z[-1,2] - z[half-1,2])}")
print(f"  held and airborne ticks: {int(held.sum())} in total, {int(held[half:].sum())} last half")
print(f"  airborne ticks: {int(air.sum())} in total, {int(air[half:].sum())} last half, "
      f"{n} ticks in flight record")
print(f"  mean valence in final 5 min: {z[-15000:,7].mean():+.8f}")
if minutes == 20:
    print(f"  first 10 min: crashes {int(z[half-1,1])}, reached {int(z[half-1,2])}, "
          f"air in min 5 through 10 {100*air[half//2:half].mean():.2f}%, "
          f"mean valence {z[:half,7].mean():+.4f}")
if asked:
    lag = 50
    want = np.array([a[0] for a in asked[:-lag]]); got = np.array([a[1] for a in asked[lag:]])
    cos = np.sum(want * got, 1) / (np.linalg.norm(want, axis=1) * np.linalg.norm(got, axis=1) + 1e-9)
    print(f"  oracle: wanted speed {np.linalg.norm(want, axis=1).mean():.2f} m/s, speed 1 s later {np.linalg.norm(got, axis=1).mean():.2f}, cosine wanted/got median {np.median(cos):+.2f}; per axis (x, y, z) gain got/wanted", np.round(np.sum(want * got, 0) / np.maximum(np.sum(want * want, 0), 1e-9), 2))
if crashlog:
    from collections import Counter
    c = Counter((x[1], x[4]) for x in crashlog)
    print("  crashes by place and engaged:", dict(c))
    late = [x for x in crashlog if x[0] >= n // 2]
    print("  last half crashes:", dict(Counter((x[1], x[4]) for x in late)), "mean tilt %.0f speed %.2f" % (np.mean([x[2] for x in late]) if late else 0, np.mean([x[3] for x in late]) if late else 0))
for i, s in enumerate(statlog):
    print(f"  stats {i * every + every:4.1f}:", " ".join(f"{k.replace('reflex_', '')}={v:.3g}" for k, v in s.items() if k.startswith("reflex_")))
