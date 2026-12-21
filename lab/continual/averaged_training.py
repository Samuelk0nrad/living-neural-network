"""Compare weight averages taken along the same 80 ms mixed-delay training trajectory."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from ..worlds.base import DT
from . import (
    balanced,
    command_interval,
    control_selection,
    core,
    demo,
    latency_selection,
    latency_training,
    rank_training,
    reached_branches,
    ring,
    screen,
    selection,
)
from .data import SHAPES
from .run import arguments, run

# Fixed before evaluating. Each pass over the normal training data takes 1,024 updates.
SUFFIXES = (32, 128, 512, 1024, 2048, 4096, 8192)
HALF_LIVES = (32, 128, 512)
CASES = ("final", *(f"mean-{n}" for n in SUFFIXES), *(f"ema-{n}" for n in HALF_LIVES), "endpoints")
RECIPE = ("ends", 4, "p0.001", "radius-square")


def flatten(weights):
    return np.concatenate([w.ravel() for w in weights])


class Averages:
    """Keep only the running sums. Every sample is a completed optimizer update."""

    def __init__(self, total, epochs, width):
        if epochs < 4 or total < epochs or total % epochs:
            raise ValueError("Expected at least four whole passes")
        self.total, self.period, self.count = total, total // epochs, 0
        self.suffix = {n: np.zeros(width) for n in SUFFIXES if n <= total}
        self.ema = {n: np.zeros(width) for n in HALF_LIVES}
        self.endpoints = np.zeros(width)
        self.alpha = {n: -np.expm1(-np.log(2) / n) for n in HALF_LIVES}

    def add(self, values):
        if self.count >= self.total:
            raise ValueError("More updates than scheduled")
        self.count += 1
        remaining = self.total - self.count
        for n, s in self.suffix.items():
            if remaining < n:
                s += values
        for n, average in self.ema.items():
            average += self.alpha[n] * (values - average)
        if remaining < 4 * self.period and remaining % self.period == 0:
            self.endpoints += values

    def results(self):
        if self.count != self.total:
            raise ValueError("Incomplete trajectory")
        # Normalize the finite EMA so the initial zero buffer has no weight.
        return {
            **{f"mean-{n}": s / n for n, s in self.suffix.items()},
            **{f"ema-{n}": s / -np.expm1(-np.log(2) * self.total / n) for n, s in self.ema.items()},
            "endpoints": self.endpoints / 4,
        }


class _ObservedLoss:
    """Observe the preceding Adam update before the next gradient, without changing core.train."""

    def __init__(self, loss, averages):
        self.loss, self.weights, self.averages = loss, loss.weights, averages
        self.started = False

    def loss_and_gradients(self, *args):
        if self.started:
            self.averages.add(flatten(self.weights))
        self.started = True
        return self.loss.loss_and_gradients(*args)


def fits(init, *, episodes=4096, epochs=8):
    """One optimizer run. Each returned model is a separate deployable network."""
    variant, ticks, _, _ = RECIPE
    if episodes < 1 or episodes % len(SHAPES):
        raise ValueError("Use equal numbers of episodes for each layout")
    net = balanced.BalancedProbe(init, "motion", True)
    n = episodes // len(SHAPES)
    rows = []
    for layout in range(len(SHAPES)):
        delays = latency_training.delays(init, layout, n, variant)
        labels = reached_branches.labelled(
            init, layout, n, net.history, variant="future", ticks=ticks, delay_ticks=delays
        )
        rows.append(rank_training.pack_branches(*labels, net.history, zero=True))
    total = epochs * sum((len(x) + 31) // 32 for x, _, _ in rows)
    averages = Averages(total, epochs, sum(w.size for w in net.weights))
    observed = _ObservedLoss(rank_training.RankLoss(net, 60.0), averages)
    updates = core.train(observed, rows, init, epochs=epochs, batch=32)
    averages.add(flatten(net.weights))  # There is no next gradient after the final update.
    models = {"final": net}
    for name, vector in averages.results().items():
        copy = deepcopy(net)
        start = 0
        for w in copy.weights:
            w[:] = vector[start : start + w.size].reshape(w.shape)
            start += w.size
        models[name] = copy
    return models, updates


def build(init, directory, reference):
    latency_selection.seeds(init)
    models, updates = fits(init)
    final = flatten(models["final"].weights)
    if tuple(models) != CASES or updates != 8192 or final.size != 4058:
        raise ValueError("Unexpected model or training budget")
    if reference is not None:
        original = demo.load(reference / f"ends-4-{init}.npz", centered=True)
        if final.tobytes() != flatten(original.weights).tobytes():
            raise ValueError(f"Unaveraged weights differ at fit {init}")
    distance = {}
    for name, model in models.items():
        demo.save(model, directory / f"{name}-{init}.npz")
        distance[name] = float(np.linalg.norm(flatten(model.weights) - final) / np.linalg.norm(final))
    return {
        "init": init,
        "updates": updates,
        "parameters": final.size,
        "checked": reference is not None,
        "distance": distance,
    }


def measure(init, case, directory):
    draws = latency_selection.seeds(init)
    _, ticks, penalty, rule = RECIPE
    net = selection.configure(demo.load(directory / f"{case}-{init}.npz", centered=True), penalty)
    row = {"init": init, "case": case, **control_selection.assess(net, ticks, rule, draws)}
    means = [np.mean([trial["mean"] for trial in row[key]]) for key in ("trials", "delayed")]
    print(f"{case} {init} ordinary {means[0]:+.5f} delayed {means[1]:+.5f}", flush=True)
    (directory / f"{case}-{init}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
    return row


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=screen.ROOT / "averaging")
    parser.add_argument(
        "--verify-against", type=Path, help="Compare final weights with the latency-selection directory"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(selection.INITS))) as pool:
        jobs = [pool.submit(build, i, args.archives, args.verify_against) for i in selection.INITS]
        trained = []
        for future in as_completed(jobs):
            trained.append(future.result())
            print("trained", trained[-1]["init"], flush=True)
    run(
        args,
        [(i, k, args.archives) for k, i in product(CASES, selection.INITS)],
        measure,
        fits=sorted(trained, key=lambda row: row["init"]),
        cases=CASES,
        recipe=RECIPE,
        bodies=screen.BODIES,
        families=ring.FAMILIES,
        lives=selection.LIVES,
        dt=DT,
        duration=command_interval.DURATION,
        delay=2,
    )
