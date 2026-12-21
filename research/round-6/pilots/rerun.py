"""Rebuild the four pilot studies from synthetic data, then compare their summaries."""

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from lab.continual import (
    balanced,
    center_path,
    context_learning,
    core,
    data,
    diverse_training,
    forecast_training,
    rank_training,
    reached_branches,
    screen,
    selection,
)

# Each tuple specifies the goal transformation, whether the alternative
# command is zero, the number of episodes and the hidden width.
FORKS = {
    "fork": ("future", True, 4096, 48),
    "forkwide": ("future-wide", True, 4096, 48),
    "forkview": ("future-view-wide", True, 4096, 48),
    "forkplain": ("future-view", True, 4096, 48),
    "forkopp": ("future", False, 4096, 48),
    "forkvopp": ("future-view-wide", False, 4096, 48),
    "doubled": ("future", True, 8192, 48),
    "big": ("future", True, 4096, 96),
    "doubleview": ("future-view-wide", True, 8192, 48),
    "bigview": ("future-view-wide", True, 4096, 96),
}
COMBINED = (*FORKS, "view", "viewold", "view4", "future4", "more", "viewmore", "widecap", "capview", "teacher2")
TRUST = ("four", "eight", "future", "wide", "projection", "zero", "gap")
LEARNED = ("path", "zero", "four")
REINFORCE = ("four", "future", "zero")
RESPONSE = ("future", "wide")


def configurations():
    """Generate the original grid without using the published rows as inputs."""
    for name in COMBINED:
        for case in ("full-slope", "ridge", "slope"):
            yield "combined", 330, name, case
    for init, name in product((330, 331, 332), TRUST):
        for case in ("correlation", "full-slope", "slope", "tenth"):
            yield "trust", init, name, case
    for name, recipe, loss in product(LEARNED, ("corr", "slope", "var", "error"), ("gap", "label", "sign", "win")):
        yield "trust", 330, name, f"{recipe}_{loss}"
    for name, recipe in product(REINFORCE, ("corr", "level", "ratio", "slope")):
        yield "reinforce", 330, name, f"{recipe}_mix"
    for init, name, case in product((340, 341), RESPONSE, ("double", "geometry", "p0.02", "project", "triple")):
        yield "response", init, name, case


def source(init, name):
    # "view" and "projection" were two names for the same fit.
    return init, "projection" if name == "view" else name


def train(init, name):
    if name in FORKS:
        variant, zero, episodes, width = FORKS[name]
        return reached_branches.fit(init, variant, zero=zero, episodes=episodes, width=width)
    if name in ("future", "wide", "projection", "path", "four"):
        return selection.fit(init, {"projection": "projected"}.get(name, name))
    if name == "eight":
        return forecast_training.fit(init, horizon=8)
    if name in ("gap", "zero"):
        return rank_training.fit(init, "zero_strong" if name == "zero" else "gap")
    if name == "future4":
        return forecast_training.fit(init, reached=True)
    if name == "viewold":
        return diverse_training.fit(init, "future-view")
    if name in ("more", "viewmore"):
        return diverse_training.fit(init, "future" if name == "more" else "future-view-wide", episodes=8192)
    if name not in ("widecap", "capview", "view4", "teacher2"):
        raise ValueError(f"Unknown pilot fit {name}")
    wide = name in ("capview", "view4")
    net = balanced.BalancedProbe(init, "motion", True, width=96 if name in ("widecap", "capview") else 48)
    prepare = diverse_training.augment(init, "future-view-wide" if wide else "future")
    rows = data.datasets(init, 4096, shapes=diverse_training.WIDE if wide else data.SHAPES, prepare=prepare)
    if name == "view4":
        rows = [tuple(x.reshape(-1, 4, *x.shape[2:]) for x in group) for group in rows]
        loss, batch = forecast_training.ForecastLoss(net, 4), 32
    else:
        loss, batch = center_path.PairLoss(net, "teacher" if name == "teacher2" else "path"), 64
    return net, core.train(loss, rows, init, epochs=8, batch=batch)


def build(directory, init, name):
    model, steps = train(init, name)
    path = directory / f"{name}-{init}.npz"
    with path.open("xb") as file:
        np.savez(file, *model.weights, width=model.width)
    return steps


def score(directory, lane, init, name, case):
    if __package__:
        from .pilot_controls import Pilot
    else:
        from pilot_controls import Pilot

    _, checkpoint = source(init, name)
    standard = case in context_learning.VARIANTS
    probe = balanced.BalancedProbe if standard else Pilot
    with np.load(directory / f"{checkpoint}-{init}.npz", allow_pickle=False) as weights:
        model = probe(init, "motion", True, width=int(weights["width"]))
        for i, w in enumerate(model.weights):
            w[:] = weights[f"arr_{i}"]
    if standard:
        model = context_learning.calibrate(model, case)
    else:
        model.configure(init, lane, case)
    if lane == "response":
        start = 44000 + 4 * (init - 340)
        seeds = range(start, start + 4)
    else:
        seeds = screen.seeds(init)
    rewards, crashes = {}, {}
    for body in screen.BODIES:
        trials = [balanced.visit(model, screen.body(body, seed), seed) for seed in seeds]
        rewards[body] = round(float(np.mean([row["mean"] for row in trials])), 8)
        if body in ("raw_drone", "cartpole", "quad"):
            crashes[body] = sum(row["crashes"] for row in trials)
    return {"lane": lane, "variant": f"{name}_{case}", "init": init, "reward": rewards, "crashes": crashes}


def batch(pool, worker, directory, jobs):
    futures = {pool.submit(worker, directory, *job): job for job in jobs}
    for i, future in enumerate(as_completed(futures), 1):
        result = future.result()
        print(f"{worker.__name__} {i}/{len(futures)}", *futures[future], flush=True)
        yield result


def replay(pool, directory, configs):
    # Schedule the expensive synthetic policy searches first.
    jobs = sorted(configs, key=lambda row: row[0] != "reinforce")
    rows = list(batch(pool, score, directory, jobs))
    order = ("combined", "trust", "reinforce", "response")
    rows.sort(key=lambda r: (order.index(r["lane"]), r["variant"], r["init"]))
    data = {"numpy": np.__version__, "bodies": screen.BODIES, "lives": screen.LIVES, "runs": rows}
    path = directory / "pilots.json"
    with path.open("x") as file:
        json.dump(data, file, allow_nan=False, separators=(",", ":"))
        file.write("\n")
    print(f"Generated {len(rows)} summaries in {path}", flush=True)
    return path


def compare(actual, reference):
    """Only read the reference after scoring. Require identical configurations and values."""

    def indexed(path):
        payload = json.loads(path.read_text())
        if tuple(payload["bodies"]) != screen.BODIES or payload["lives"] != screen.LIVES:
            raise ValueError(f"Different trial coverage in {path}")
        rows = payload["runs"]
        keys = {(r["lane"], r["init"], r["variant"]): r for r in rows}
        if len(keys) != len(rows):
            raise ValueError(f"Duplicate configurations in {path}")
        return keys

    current, expected = indexed(actual), indexed(reference)
    mismatches = [k for k in sorted(current.keys() | expected.keys()) if current.get(k) != expected.get(k)]
    for key in mismatches:
        print(f"{key} generated {current.get(key)} expected {expected.get(key)}")
    if mismatches:
        raise SystemExit(f"{len(mismatches)} pilot summaries differ")
    print(f"All {len(current)} summaries match the archive")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--check", action="store_true", help="Compare the completed run to the original archive")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    directory = Path(tempfile.mkdtemp(prefix="pilot-rerun-"))
    print(f"Fresh run directory {directory}", flush=True)
    configs = list(configurations())
    fits = list(dict.fromkeys(source(i, n) for _, i, n, _ in configs))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(batch(pool, build, directory, fits))
        actual = replay(pool, directory, configs)
    if args.check:
        compare(actual, Path(__file__).resolve().parents[1] / "data" / "pilots.json")


if __name__ == "__main__":
    main()
