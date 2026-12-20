"""Diagnostic: the expert (+0.3 noise) drives for `teach` minutes while the brain learns
from it; then the brain drives for `own` minutes. Prints mean valence per 20 s."""
import sys
import numpy as np
from lab import life as L
from lab.brains import load
from lab.api import Brain

spec, life_opts, teach, own, seed = sys.argv[1], eval(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
WORLD = {}

def planner_of(b):
    while not hasattr(b, "board"):
        b = b.inner
    return b

class Teacher(Brain):
    def __init__(self, inner, ticks):
        super().__init__(seed)
        self.inner, self.ticks, self.t = inner, ticks, 0
        self.wiring = L.Wiring(seed, "#0")
        self.noise = np.random.default_rng(99)
    def attach(self, port): self.inner.attach(port)
    def detach(self, name): self.inner.detach(name)
    @property
    def prediction(self): return self.inner.prediction
    def step(self, senses, valence, dt):
        out = self.inner.step(senses, valence, dt)
        self.t += 1
        if self.t > self.ticks:
            return out
        world = WORLD["w"]
        p = planner_of(self.inner)
        acts = world.expert()
        cmds = {}
        for port in world.ports():
            if port.kind != "actuator":
                continue
            alias, order, sign = self.wiring.plug(port)
            a = np.clip(np.asarray(acts[port.name], float) + 0.3 * self.noise.standard_normal(port.size), -1, 1)
            c = a[order] * sign
            cmds[alias] = c
            p.last_u[p.board.slots[alias]] = c
        return cmds

life = L.Life("t", (L.Phase("tracker", teach + own, life_opts),))
log = []
def watch(tick, world, senses, actions, valence):
    WORLD["w"] = world
    log.append((valence, float(np.any(np.abs(world.pos) >= 1.5))))
# the first step happens before watch is called: seed WORLD with a probe life? set lazily
import lab.worlds.tracker as T
orig = T.Tracker.__init__
def init(self, *a, **k):
    orig(self, *a, **k); WORLD["w"] = self
T.Tracker.__init__ = init
rec = L.live(life, seed, brain=Teacher(load(spec)(seed), int(teach * 3000)), watch=watch)
a = np.array(log)
B = 1000
print(f"{spec} {life_opts} seed {seed} {rec.error[-300:]}")
print("  ".join(f"{a[i:i+B,0].mean():+.2f}" for i in range(0, len(a), B)), "| own-phase mean", f"{a[int(teach*3000):,0].mean():+.2f}", "wall", f"{a[int(teach*3000):,1].mean():.2f}")
