"""Shared development trials for finding a better general controller."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from . import balanced, center_path, demo
from .core import train
from .data import SHAPES, datasets
from .generalize import make_body
from .goals import shifted_examples
from .polar import PolarArm
from .rover import Rover
from .run import arguments, run

INITS = (330, 331, 332)
BODIES = center_path.BODIES
ROOT = Path(__file__).resolve().parents[1] / ".cache" / "r6"
REFERENCE = ROOT / "reference"
LIVES = 4


def body(name, seed):
    if name == "polar":
        return PolarArm(seed)
    if name == "rover":
        return Rover(seed)
    return make_body(name, seed)


def seeds(init):
    if init not in INITS:
        raise ValueError("This runner is reserved for development seeds")
    start = 43000 + (init - INITS[0]) * LIVES
    return range(start, start + LIVES)


def evaluate(model, init):
    return [
        {"body": name, "seed": seed, **balanced.visit(model, body(name, seed), seed)}
        for name, seed in product(BODIES, seeds(init))
    ]


def save(model, init, variant, steps, directory, *, archive=True):
    """Save each fit separately so concurrent candidates can share reference data."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    label = f"{variant}-{init}"
    if archive:
        demo.save(model, directory / f"{label}.npz")
    row = {
        "init": init,
        "variant": variant,
        "updates": steps,
        "parameters": sum(w.size for w in model.weights),
        "trials": evaluate(model, init),
    }
    destination = directory / f"{label}.json"
    tmp = destination.with_suffix(".json.part")
    tmp.write_text(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(destination)
    return row


def fit(init, variant="centered"):
    if variant == "centered":
        return balanced.fit(init, "motion", True)
    if variant not in ("path", "teacher"):
        raise ValueError("Unknown reference")
    data = datasets(init, center_path.EPISODES, shapes=SHAPES, prepare=shifted_examples(center_path.pairs, init))
    model = balanced.BalancedProbe(init, "motion", True)
    updates = train(
        center_path.PairLoss(model, variant), data, init, epochs=center_path.PASSES, batch=center_path.BATCH
    )
    return model, updates


def reference(init, variant):
    model, steps = fit(init, variant)
    return save(model, init, variant, steps, REFERENCE)


def summary(rows):
    for name in BODIES:
        trials = [r for row in rows for r in row["trials"] if r["body"] == name]
        print(name, f"{np.mean([r['mean'] for r in trials]):+.5f}", sum(r["crashes"] for r in trials))


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, list(product(INITS, ("centered", "path", "teacher"))), reference, bodies=BODIES, lives=LIVES)
