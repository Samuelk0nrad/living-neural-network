"""Can the layer's seven numbers locate the target on unseen frames?

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.2.1-experiments/measure_offsets.py

The same smooth random driver moves the body for every front end. The eyes get the
first half of six minutes with valence exactly as in the bench. No target, decoy or
position label enters an eye. At the halfway point stop teaching even if no eye has
opened. A decoder fitted on quarter three predicts offsets on quarter four. A second
decoder learns from quarter three of the other two seeds to test if a change in the
target's appearance changes what the numbers mean. All diagnostics are outside the
brain and the drivers don't see them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from lab.brains.eyes import Eyes
from lab.brains.senses import Picture
from lab.life import Wanderer
from lab.worlds import DT, WORLDS

OUT = Path(__file__).with_name("offsets.json")
SEEDS = (0, 1, 2)
TICKS = round(6 * 60 / DT)
STRIDE = 5


def collect(seed, twin):
    world = WORLDS["scene"](seed=seed * 1000, twin=twin)
    driver = Wanderer(seed)
    motors = [p for p in world.ports() if p.kind == "actuator"]
    port = next(p for p in world.ports() if p.modality == "image")
    formula = Picture(port.shape)
    eyes = {}
    for kind in ("pretrained", "random", "pixels"):
        opts = {"depth": "pixels"} if kind == "pixels" else {"weights": kind}
        layer = Eyes(seed, inner="noise", **opts)
        layer.attach(port)
        eyes[kind] = layer.eyes[port.name]

    values, valence = {}, 0.0
    for t in range(TICKS):
        raw = world.sense()[port.name]
        if t < TICKS // 2:
            for eye in eyes.values():
                if not eye.ready:
                    eye.see(raw, valence)
        elif t % STRIDE == 0:
            pos = world.body.pos.copy()
            row = {
                "pos": np.r_[pos, pos**2, pos**3, pos.prod(), np.abs(pos)],
                "target": world.body.target - pos,
                "other": world.others[0] - pos,
                "formula": formula(raw),
            }
            for name, eye in eyes.items():
                # An eye that never opened offers no information. It must not be
                # given new valence on test frames in order to choose a template.
                features = eye.see(raw, 0) if eye.ready else np.zeros(eye.size)
                row[name] = features
                row[name + "_top"] = features[5:7]
                if name == "pretrained" and eye.ready:
                    old = eye.kappa
                    eye.kappa = 0.0
                    row["no_threshold"] = eye.see(raw, 0)
                    eye.kappa = old
                elif name == "pretrained":
                    row["no_threshold"] = np.zeros(eye.size)
            for key, x in row.items():
                values.setdefault(key, []).append(x)
        valence = world.step(driver.act(motors))
    opened = {name: {"cell": eye.chosen, "tick": eye.n if eye.ready else None} for name, eye in eyes.items()}
    return {key: np.asarray(x, dtype=float) for key, x in values.items()}, opened


def errors(train, test, what, features):
    """Total squared error, one number per axis. The intercept is not penalised."""
    x = np.hstack([train[f] for f in features])
    z = np.hstack([test[f] for f in features])
    y = train[what]
    mu, sigma = x.mean(axis=0), x.std(axis=0) + 1e-9
    x, z = (x - mu) / sigma, (z - mu) / sigma
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean(axis=0)))
    return ((test[what] - y.mean(axis=0) - z @ weights) ** 2).sum(axis=0)


def decode(trials, seed, cross):
    """Portion of offset error removed beyond knowing the puck's position."""
    train_seeds = [s for s in SEEDS if (s != seed) == cross]
    half = len(trials[seed]["target"]) // 2
    train = {k: np.vstack([trials[s][k][:half] for s in train_seeds]) for k in trials[seed]}
    test = {k: x[half:] for k, x in trials[seed].items()}
    scores = {}
    for what in ("target", "other"):
        position_only = errors(train, test, what, ["pos"])
        if (position_only <= 0).any():
            raise ValueError(f"position alone perfectly predicts {what}")
        for key in test:
            if key in ("pos", "target", "other"):
                continue
            both = errors(train, test, what, ["pos", key])
            scores.setdefault(key, {})[what] = float(np.mean(1 - both / position_only))
    return scores


def main():
    result = {"ticks": TICKS, "stride": STRIDE, "seeds": SEEDS, "lives": {}}
    for life in ("look", "look_twin"):
        trials, opened = {}, {}
        for seed in SEEDS:
            trials[seed], opened[seed] = collect(seed, life == "look_twin")
            print(life, seed, opened[seed], flush=True)
        rows = {}
        for seed in SEEDS:
            rows[seed] = {
                "opened": opened[seed],
                "same": decode(trials, seed, False),
                "other_seeds": decode(trials, seed, True),
            }
        result["lives"][life] = rows
        for test in ("same", "other_seeds"):
            print(f"{life} ({test})        target / first other")
            for name in rows[0][test]:
                scores = [rows[s][test][name] for s in SEEDS]
                numbers = [np.mean([score[what] for score in scores]) for what in ("target", "other")]
                print(f"  {name:20s} {numbers[0]:+.3f} / {numbers[1]:+.3f}", flush=True)
    draft = OUT.with_suffix(f".{os.getpid()}.tmp")
    draft.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    draft.replace(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
