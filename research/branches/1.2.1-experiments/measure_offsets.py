"""Can the layer's seven numbers locate the target on unseen frames?

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.2.1-experiments/measure_offsets.py --jobs 3

The same smooth random driver moves the body for every front end. The eyes get the
first half of six minutes with valence exactly as in the bench. No target, decoy or
position label enters an eye. At the halfway point stop teaching even if no eye has
opened. A decoder fitted on quarter three predicts offsets on quarter four. A second
decoder learns from quarter three of the other two seeds to test if a change in the
target's appearance changes what the numbers mean. All diagnostics are outside the
brain and the drivers don't see them.

The optional --wait-full-window follow-up postpones template selection until
the end of minute three. It saves a separate result and leaves the default
run and its images untouched.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from lab.brains.eyes import Eyes
from lab.brains.senses import Picture
from lab.life import Wanderer
from lab.worlds import DT, WORLDS
from lab.worlds.scene import SPAN

OUT = Path(__file__).with_name("offsets.json")
SEEDS = (0, 1, 2)
TICKS = round(6 * 60 / DT)
STRIDE = 5
CONFIGS = {
    "pretrained": {},
    "random": {"weights": "random"},
    "pixels": {"depth": "pixels"},
    "conv1": {"depth": "conv1"},
    "fire5": {"depth": "fire5"},
    "one_cell": {"cells": 1},
}
PANELS = ("conv1", "pretrained", "fire5", "random", "pixels")


def snapshot(world, raw, eyes):
    """One fixed frame per twin life. The two labels are drawn only on the source image."""
    row = {
        "picture": raw.reshape(world.pixels, world.pixels, 3),
        "target": (world.body.target - world.body.pos) / SPAN,
        "twin": (world.others[0] - world.body.pos) / SPAN,
    }
    for kind in PANELS:
        eye = eyes[kind]
        if eye.ready:
            response = eye._maps(raw) @ eye.template
            row[kind] = np.maximum((response - eye.m) / eye.sd - eye.kappa, 0)
    return row


def draw_maps(snapshots):
    """Compare location, with each map scaled independently to show its brightest spot."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 6, figsize=(12, 6.7))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.855, bottom=0.065, wspace=0.025, hspace=0.035)
    fig.suptitle("Which object did the eye learn to follow?", fontsize=17, y=0.98)
    fig.text(0.5, 0.914, "Same frame at minute 3 in each twin life. On the picture, + marks the target and ○ the twin.",
             ha="center", fontsize=11)
    for ax, title in zip(axes[0], ("Camera", "First layer", "Fire 3", "Fire 5", "Random fire 3", "Pooled colour")):
        ax.set_title(title, fontsize=11, pad=5)
    for seed, row in enumerate(axes):
        trial = snapshots[seed]
        for ax in row:
            ax.set(xticks=[], yticks=[], xlim=(-1, 1), ylim=(1, -1), aspect="equal")
            for edge in ax.spines.values():
                edge.set_visible(False)
        row[0].set_ylabel(f"Seed {seed}", fontsize=11)
        extent = (-1, 1, 1, -1)
        row[0].imshow(trial["picture"], extent=extent)
        for key, marker in (("twin", "o"), ("target", "+")):
            for colour, width in (("black", 4), ("white", 2)):
                row[0].plot(*trial[key], marker=marker, markersize=11, markeredgewidth=width,
                            color=colour, markerfacecolor="none")
        for name, ax in zip(PANELS, row[1:]):
            if name in trial:
                ax.imshow(trial[name], extent=extent, origin="upper", interpolation="nearest", cmap="inferno", vmin=0)
            else:
                ax.set_facecolor("#e6eaed")
                ax.text(0, 0, "Closed", color="#3a4955", va="center", ha="center")
    fig.text(0.5, 0.019, "Each map uses its own brightness scale. Closed means no template qualified in three minutes.",
             ha="center", fontsize=10)
    fig.savefig(OUT.with_name("twin-maps.png"), dpi=150)
    plt.close(fig)


def collect(seed, twin, configs=CONFIGS, save_picture=True):
    world = WORLDS["scene"](seed=seed * 1000, twin=twin)
    driver = Wanderer(seed)
    motors = [p for p in world.ports() if p.kind == "actuator"]
    port = next(p for p in world.ports() if p.modality == "image")
    formula = Picture(port.shape)
    eyes = {}
    for kind, opts in configs.items():
        layer = Eyes(seed, inner="noise", **opts)
        layer.attach(port)
        eyes[kind] = layer.eyes[port.name]

    values, valence, picture = {}, 0.0, None
    for t in range(TICKS):
        raw = world.sense()[port.name]
        if t < TICKS // 2:
            for eye in eyes.values():
                if not eye.ready:
                    eye.see(raw, valence)
        elif t % STRIDE == 0:
            if save_picture and twin and t == TICKS // 2:
                picture = snapshot(world, raw, eyes)
            pos = world.body.pos.copy()
            row = {
                "pos": np.r_[pos, pos**2, pos**3, pos.prod(), np.abs(pos)],
                "target": world.body.target - pos,
                "other": world.others[0] - pos,
                "formula": formula(np.asarray(raw, dtype=float)),
            }
            for name, eye in eyes.items():
                # An eye that never opened offers no information. It must not be
                # given new valence on test frames in order to choose a template.
                features = eye.see(raw, 0) if eye.ready else np.zeros(eye.size)
                row[name] = features
                if name in ("pretrained", "random", "pixels"):
                    row[name + "_top"] = features[5:7]
                if name == "pretrained":
                    row["pretrained_centre"] = features[2:4]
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
    return {key: np.asarray(x, dtype=float) for key, x in values.items()}, opened, picture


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
    train_seeds = [s for s in SEEDS if s != seed] if cross else [seed]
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


def measure(pool, life, configs, save_picture):
    trials, opened, pictures = {}, {}, {}
    pending = {pool.submit(collect, seed, life == "look_twin", configs, save_picture): seed for seed in SEEDS}
    for future in as_completed(pending):
        seed = pending[future]
        trials[seed], opened[seed], pictures[seed] = future.result()
        print(life, seed, opened[seed], flush=True)
    rows = {}
    for seed in SEEDS:
        rows[seed] = {
            "opened": opened[seed],
            "same": decode(trials, seed, False),
            "other_seeds": decode(trials, seed, True),
        }
    for test in ("same", "other_seeds"):
        print(f"{life} ({test})        target / first other")
        for name in rows[0][test]:
            scores = [rows[s][test][name] for s in SEEDS]
            numbers = [np.mean([score[what] for score in scores]) for what in ("target", "other")]
            print(f"  {name:20s} {numbers[0]:+.3f} / {numbers[1]:+.3f}", flush=True)
    return rows, pictures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--wait-full-window", action="store_true", help="delay fitting until the final training tick")
    args = parser.parse_args()
    configs, output = CONFIGS, OUT
    if args.wait_full_window:
        configs = {k: {**CONFIGS[k], "learn": TICKS // 2} for k in ("pretrained", "random", "conv1")}
        output = OUT.with_name("offsets-delayed.json")
    result = {"ticks": TICKS, "stride": STRIDE, "seeds": SEEDS, "configs": configs, "lives": {}}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        result["lives"]["look"], _ = measure(pool, "look", configs, False)
        result["lives"]["look_twin"], twin_maps = measure(pool, "look_twin", configs, not args.wait_full_window)
    draft = output.with_suffix(f".{os.getpid()}.tmp")
    draft.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    draft.replace(output)
    print(f"saved {output}")
    if not args.wait_full_window:
        draw_maps(twin_maps)


if __name__ == "__main__":
    main()
