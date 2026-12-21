"""Fit the same two-step predictor with up to 128 real transitions of context."""

import hashlib
import json
from itertools import product
from pathlib import Path
from time import process_time

import numpy as np

from .. import (
    control_selection,
    file_trials,
    latency_selection,
    rank_training,
    selection,
)
from ..core import train
from ..data import SHAPES
from ..run import arguments, run
from . import motion, retrieval, streams, trust

SOURCE = trust.FOLDER / "data/horizon.json"
OUTPUT = trust.CACHE / "horizon"
LENGTH = 256
VISITS = 512
MODES = ("attention", "signed")
HISTORIES = (8, 32, 128)
# Width, motion history, projection size, mixing. Only the motion history varies within each group.
CASES = {
    "original": (48, 8, 0, "original"),
    **{f"{mode}-{h}": (41, h, 16, mode) for mode, h in product(MODES, HISTORIES)},
}


def model(init, case):
    width, history, size, mode = CASES[case]
    net = retrieval.Predictor(init, width, history, size, mode)
    if sum(w.size for w in net.weights) != motion.COUNTS[width] or net.reward_window != 8:
        raise ValueError("Unexpected predictor dimensions")
    return net


def _digest(arrays):
    signature = hashlib.sha256()
    for array in arrays:
        signature.update(np.ascontiguousarray(array).view(np.uint8))
    return signature.hexdigest()


def fit(init, case, *, record=None):
    """Keep the original optimizer and shuffle order. Hash the raw visits before windowing."""
    net = model(init, case)
    data, hashes = [], []
    for layout in range(len(SHAPES)):
        raw = streams.labelled(init, layout, VISITS // len(SHAPES), LENGTH)
        hashes.append(_digest(raw))
        data.append(streams.pack(raw, net.history))
    if any(len(x[0]) != motion.NUM_FORKS // len(SHAPES) for x in data):
        raise ValueError("Mismatched fork count")
    if record is not None:
        record.update(layout_sha256=hashes, initial_sha256=_digest(net.weights))
    steps = train(retrieval.Objective(net, 60), data, init, epochs=8, batch=32)
    if steps != motion.UPDATES:
        raise ValueError("Mismatched update count")
    return net, steps


def load(path, case):
    return motion.load(path, case, factory=model)


def measure(init, case, folder):
    seeds = latency_selection.seeds(init)
    path = motion.checkpoint(folder, case, init)
    record = {"init": init, "case": case}
    start = process_time()
    trained, updates = fit(init, case, record=record)
    motion.save(trained, path, case)
    net = load(path, case)
    if any(not np.array_equal(a, b) for a, b in zip(trained.weights, net.weights, strict=True)):
        raise ValueError("Checkpoint changed the weights")
    for w in net.weights:
        w.flags.writeable = False
    record.update(
        updates=updates,
        parameters=sum(w.size for w in net.weights),
        sha256=file_trials.fingerprint(path),
        training_cpu_s=process_time() - start,
    )
    print(f"Trained {case} {init} in {record['training_cpu_s']:.1f} CPU s", flush=True)
    start = process_time()
    record.update(control_selection.assess(net, 4, "radius-square", seeds))
    record["assessment_cpu_s"] = process_time() - start
    path.with_suffix(".json").write_text(json.dumps(record, allow_nan=False) + "\n")
    return record


def settings():
    return {
        **motion.settings(),
        "cases": CASES,
        "length": LENGTH,
        "visits": VISITS,
        "stride": rank_training.STRIDE,
        "reward_window": 8,
        "training": "ends",
        "calibration": "p0.001",
        "passes": 8,
        "batch": 32,
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    args = parser.parse_args()
    # Interleave settings so long and short contexts share the same background load.
    jobs = [(i, k, args.folder) for i, k in product(selection.INITS, CASES)]
    run(args, jobs, measure, **settings())
