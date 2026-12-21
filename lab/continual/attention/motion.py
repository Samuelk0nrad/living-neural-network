"""Train full shared motion and reward predictors with or without temporal retrieval."""

import json
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np

from .. import (
    capacity,
    control_selection,
    file_trials,
    latency_selection,
    rank_training,
    ring,
    screen,
    selection,
)
from ..core import train
from ..data import SHAPES
from ..run import arguments, run
from . import retrieval, streams, trust

OUTPUT = trust.CACHE / "motion"
SOURCE = trust.FOLDER / "data/motion.json"
# Each setting fixes generated commands per visit, dynamics width, history, projection size, mixing.
CASES = {
    "original": (32, 48, 8, 0, "original"),
    "attention": (32, 41, 8, 16, "attention"),
    "signed": (32, 41, 8, 16, "signed"),
    "wide": (32, 96, 8, 0, "original"),
    "wide-attention": (32, 82, 8, 32, "attention"),
    "wide-signed": (32, 82, 8, 32, "signed"),
    "long-original": (128, 48, 8, 0, "original"),
    **{f"long-{mode}-{h}": (128, 41, h, 16, mode) for mode, h in product(("attention", "signed"), (8, 32))},
}
COUNTS = {48: 4058, 41: 4073, 96: 12410, 82: 12506}
NUM_FORKS = 32768
UPDATES = 8192
REFERENCE = {"original": "base", "wide": "w96"}


def model(init, case):
    _, width, history, size, mode = CASES[case]
    net = retrieval.Predictor(init, width, history, size, mode)
    if sum(w.size for w in net.weights) != COUNTS[width] or net.reward_window != 8:
        raise ValueError("Unexpected predictor dimensions")
    return net


def fit(init, case, *, forks=NUM_FORKS, passes=8):
    net = model(init, case)
    length = CASES[case][0]
    n, rem = divmod(forks * rank_training.STRIDE, length * len(SHAPES))
    if not n or rem:
        raise ValueError("Unbalanced layout counts")
    data = [streams.pack(streams.labelled(init, layout, n, length), net.history) for layout in range(len(SHAPES))]
    steps = train(retrieval.Objective(net, 60), data, init, epochs=passes, batch=32)
    return net, steps


def checkpoint(folder, case, init):
    return folder / f"{case}-{init}.npz"


def save(net, path, case):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".npz.part")
    with part.open("wb") as stream:
        np.savez(stream, case=case, **{f"w{i}": w for i, w in enumerate(net.weights)})
    part.replace(path)


def load(path, case, *, factory=model):
    """Only numeric parameters are restored. Apply the same inference calibration as in Round 6."""
    net = factory(0, case)
    with np.load(path, allow_pickle=False) as archive:
        if archive["case"].item() != case or len(archive) != len(net.weights) + 1:
            raise ValueError("Unexpected motion checkpoint")
        for i, w in enumerate(net.weights):
            stored = archive[f"w{i}"]
            if stored.shape != w.shape or stored.dtype != w.dtype or not np.isfinite(stored).all():
                raise ValueError("Unusable prediction parameters")
            w[:] = stored
    net.penalty = 0.001
    return net


def verify(init, case, net, results):
    earlier = REFERENCE[case]
    path = screen.ROOT / "capacity" / f"{earlier}-{init}.npz"
    reference = capacity.load(path) if path.is_file() else capacity.fit(init, earlier)[0]
    if any(not np.array_equal(a, b) for a, b in zip(reference.weights, net.weights, strict=True)):
        raise ValueError("Reference training changed")
    raw = json.loads((file_trials.FOLDER / "data/capacity.json").read_text())
    row = next(r for r in raw["runs"] if r["case"] == earlier and r["init"] == init)
    if any(results[k] != row[k] for k in ("trials", "delayed", "goals", "moving")):
        raise ValueError("Reference visits changed")


def measure(init, case, folder):
    seeds = latency_selection.seeds(init)
    t0 = process_time()
    path = checkpoint(folder, case, init)
    net, updates = fit(init, case)
    if updates != UPDATES:
        raise ValueError("Unmatched update count")
    save(net, path, case)
    net = load(path, case)
    training_s = process_time() - t0
    print(f"Trained {case} {init} in {training_s:.1f} CPU s", flush=True)
    start = process_time()
    results = control_selection.assess(net, 4, "radius-square", seeds)
    timings = {"training_cpu_s": training_s, "assessment_cpu_s": process_time() - start}
    path.with_suffix(".times.json").write_text(json.dumps(timings, allow_nan=False) + "\n")
    if case in REFERENCE:
        verify(init, case, net, results)
    row = {
        "init": init,
        "case": case,
        "updates": updates,
        "parameters": sum(w.size for w in net.weights),
        "sha256": file_trials.fingerprint(path),
        **results,
    }
    path.with_suffix(".json").write_text(json.dumps(row, allow_nan=False) + "\n")
    print(
        case, init, *[round(float(np.mean([t["mean"] for t in row[k]])), 5) for k in ("trials", "delayed")], flush=True
    )
    return row


def settings():
    return {
        "cases": CASES,
        "inits": selection.INITS,
        "bodies": screen.BODIES,
        "families": ring.FAMILIES,
        "lives": selection.LIVES,
        "proposals": "radius-square",
        "ticks": 4,
        "forks": NUM_FORKS,
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args, [(i, k, args.folder) for k, i in product(CASES, selection.INITS)], measure, **settings())
