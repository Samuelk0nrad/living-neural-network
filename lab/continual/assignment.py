"""Intervene on frozen, centered signal weights and decode signal groups after each visit."""

from copy import copy
from itertools import product

import numpy as np

from . import balanced
from .demo import load
from .generalize import make_body
from .results import read
from .run import arguments, run

INITS = range(250, 256)
LIVES = 8
BODIES = ("tracker", "arm")
MODES = ("aligned", "mean", "rotated", "first")


class Assignment:
    """One inference-only hook per visit. Never alter the underlying weights."""

    def __init__(self, mode, gain):
        if mode not in MODES:
            raise ValueError(f"Unknown intervention {mode}")
        self.mode = mode
        self.gain = gain
        self.first = None
        self.applied = []

    def __call__(self, past, sensors):
        if past.ndim != 2:
            raise ValueError("This intervention is for single-history inference only")
        values, trace = self.gain(past, sensors)
        if self.mode == "mean":
            values = np.full_like(values, values.mean())
        elif self.mode == "rotated":
            values = np.roll(values, 1, axis=0)
        elif self.mode == "first":
            if self.first is None:
                self.first = values.copy()
            values = self.first
        self.applied.append(values[:, 0].copy())
        return values, trace


def groups(applied, body):
    """Use the lab port order only after all choices have been made."""
    gains = np.stack(applied)
    ports = [p for p in body._world.ports() if p.kind == "sensor"]
    if tuple(p.name for p in ports) not in (("motion", "camera"), ("joints", "eye")):
        raise ValueError("No offset labels for this body")
    target = body._order >= ports[0].size
    offsets, others = gains[:, target], gains[:, ~target]
    return {
        "offset": float(offsets.mean()),
        "other": float(others.mean()),
        "both": float(np.mean(offsets.min(axis=1) > others.max(axis=1))),
    }


def trial(model, name, seed):
    cases = {}
    for mode in MODES:
        body = make_body(name, seed)
        probe = copy(model)
        probe._gain = hook = Assignment(mode, model._gain)
        cases[mode] = balanced.visit(probe, body, seed)
        if mode == "aligned":
            cases[mode]["groups"] = groups(hook.applied, body)
    return {"body": name, "seed": seed, "cases": cases}


def exploratory():
    """Recreate all eight tracker visits of the first archived fit before changing gains."""
    model = load(centered=True)
    records = next(r["native"] for r in read("center-check")["runs"] if r["centered"] and r["init"] == 200)
    expected = {t["seed"]: t for t in records if t["body"] == "tracker"}
    cases = [trial(model, "tracker", seed) for seed in range(27100, 27108)]
    for t in cases:
        for key, value in t["cases"]["aligned"].items():
            if key != "groups" and value != expected[t["seed"]][key]:
                raise RuntimeError(f"Archived tracker fit diverged at {t['seed']} on {key}")
    return {"init": 200, "trials": cases}


def measure(init):
    model, steps = balanced.fit(init, "motion", True)
    first = 32000 + (init - INITS.start) * LIVES
    return {
        "init": init,
        "parameters": sum(w.size for w in model.weights),
        "updates": steps,
        "trials": [trial(model, body, seed) for body, seed in product(BODIES, range(first, first + LIVES))],
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        [(i,) for i in INITS],
        measure,
        public=BODIES,
        modes=MODES,
        episodes=balanced.EPISODES,
        epochs=balanced.PASSES,
        archive=exploratory(),
    )
