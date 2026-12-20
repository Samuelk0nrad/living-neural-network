"""What does a request do once the reflex holds? python requests.py [reflex options]
Trains the reflex with a still inner brain for 90 s, then applies held requests of +-1 on
each motor and on 'synergy' combinations for 2 s each, recording the body's response."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from ast import literal_eval
from lab.life import live, Life, Phase
from lab.brains.reflex import Reflex
from lab.api import Brain
np.set_printoptions(precision=2, suppress=True, linewidth=200)
opts = {k: literal_eval(v) for k, _, v in (o.partition("=") for o in filter(None, (sys.argv[1] if len(sys.argv) > 1 else "").split(",")))}

from lab.brains.planner import Planner
class Script(Brain):
    """The planner until the test starts, then scripted requests (zero between them)."""
    def __init__(self, seed=0):
        super().__init__(seed); self.ports = {}; self.cmd = None; self.planner = Planner(seed); self.testing = False
    def attach(self, p): self.ports[p.name] = p; self.planner.attach(p)
    def detach(self, n): self.ports.pop(n, None); self.planner.detach(n)
    def step(self, s, v, dt):
        if not self.testing:
            return self.planner.step(s, v, dt)
        return {p.name: (self.cmd if self.cmd is not None else np.zeros(p.size)) for p in self.ports.values() if p.kind == "actuator"}

seed = int(opts.pop("seed", 0))
inner = Script(seed)
b = Reflex(seed, inner=inner, **opts)
T0 = 9000  # 3 minutes under the planner
tests = []
for j in range(4):
    for sgn in (1, -1):
        e = np.zeros(4); e[j] = sgn
        tests.append((f"motor {j} {sgn:+d}", e))
for k in range(len(tests)):
    pass
log = []
def watch(t, w, s, a, v):
    if t < T0:
        return
    inner.testing = True
    k, r = divmod(t - T0, 200)  # 2 s request, then 2 s rest
    if k >= len(tests):
        inner.cmd = None
        return
    inner.cmd = tests[k][1] if r < 100 else None
    log.append((k, r, w.vel.copy(), w.rot[:, 2].copy(), w.pos.copy(), w.omega.copy(), w.down, b.engaged))
life = Life("x", (Phase("quad", (T0 + 200 * len(tests)) / 3000 + 0.01, {"course": "open"}),))
live(life, seed, b, watch=watch)
rows = log
for k, (name, e) in enumerate(tests):
    sel = [x for x in rows if x[0] == k]
    if not sel:
        continue
    start = sel[0]
    end = [x for x in sel if x[1] == 99][0]
    after = sel[-1]
    v = end[2]
    tilt = np.degrees(np.arccos(np.clip(end[3][2], -1, 1)))
    print(f"{name:14s} after 2 s: vel {v} (speed {np.linalg.norm(v):.2f}) tilt {tilt:4.1f} yaw rate {end[5][2]:+.2f} dpos {end[4]-start[4]}  | 2 s later vel {after[2]} crashed {any(x[6] for x in sel)} engaged {all(x[7] for x in sel)}")
