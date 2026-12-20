"""Diagnostic only: the planner given idealised sound features computed from the truth.

A scratch subclass of the tracker adds a vector port 'ideal' (camera off) whose content
is a noise-free function of where target (and decoy) are, in one of several forms.
"""
import sys
import numpy as np
from lab import life as L
from lab.worlds import WORLDS
from lab.worlds.tracker import Tracker, MICS, HEARING
from lab.api import Port
from lab.brains import load

FORM = sys.argv[1]; minutes = float(sys.argv[2]); seed = int(sys.argv[3]); spec = sys.argv[4] if len(sys.argv) > 4 else "planner"
UNIT = np.log10(1 + 0.5 / 1e-3)

def amp(offset):
    d = np.linalg.norm(offset)
    facing = np.maximum(0.0, MICS @ offset / np.sqrt(d**2 + 0.01))
    return (0.25 + facing) / (1 + (d / HEARING) ** 2)

def form(offset):
    a = amp(offset)
    if FORM.startswith("log"):
        return np.log10(1 + a**2 / 2 / 1e-3) / UNIT
    if FORM.startswith("amp"):
        return a
    if FORM.startswith("rel"):
        l = np.log10(1 + a**2 / 2 / 1e-3) / UNIT
        return np.r_[l.mean(), l[:3] - l.mean()]
    if FORM.startswith("offset"):
        return offset

class Ideal(Tracker):
    def ports(self):
        n = len(form(np.zeros(2))) * (2 if FORM.endswith("+decoy") else 1)
        return [p for p in super().ports()] + [Port("ideal", "sensor", n)]
    def _fresh_senses(self):
        s = super()._fresh_senses()
        v = form(self.target - self.pos)
        if FORM.endswith("+decoy"):
            v = np.r_[v, form(self.decoy - self.pos)]
        s["ideal"] = v
        return s

WORLDS["ideal"] = Ideal
life = L.Life("ideal", (L.Phase("ideal", minutes, {"camera": False}),))
log = []
rec = L.live(life, seed, brain=load(spec)(seed), watch=lambda t, w, s, a, v: log.append((v, float(np.any(np.abs(w.pos) >= 1.5)))))
a = np.array(log)
q = len(a) // 4
print(f"{FORM:14s} seed {seed}: valence per quarter " + " ".join(f"{a[i*q:(i+1)*q,0].mean():+.2f}" for i in range(4)) + f"  wall {a[:,1].mean():.2f} {rec.error[-200:]}")
