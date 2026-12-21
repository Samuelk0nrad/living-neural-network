"""Evaluate feedback estimators on the same closed-loop development visits."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from .. import (
    adaptive_reward,
    control_selection,
    file_trials,
    latency_selection,
    ring,
    scale_current,
    selection,
)
from .. import screen as trials
from ..run import arguments, run
from . import fit, trust

SOURCE = trust.FOLDER / "data/memory.json"


def verify_original(record, init, case):
    old = json.loads(adaptive_reward.SOURCE.read_text())["runs"]
    key = "fixed8" if case == "fixed8" else "last16-check2"
    original = next(row for row in old if row["init"] == init and row["case"] == key)
    if any(record[k] != original[k] for k in ("trials", "delayed", "goals", "moving")):
        raise ValueError(f"{init} {case} failed to reproduce the original visits")


def estimator(path, init, case, folder):
    net = trust.load(path, case, folder, init)
    source = file_trials.fingerprint(path)
    record = {"case": case, "init": init, "source": source, "parameters": sum(w.size for w in net.weights)}
    if case in trust.LEARNED:
        model = trust.checkpoint(folder, case, init)
        saved = json.loads(model.with_suffix(".json").read_text())
        if (
            any(record[k] != saved[k] for k in record)
            or saved["weights"] != file_trials.fingerprint(model)
            or saved["updates"] != 1024
        ):
            raise ValueError("The learned estimator changed")
        record.update(saved)
    return net, record


def measure(init, case, base, folder):
    draws = latency_selection.seeds(init)
    path = trust.base_file(init, base)
    net, record = estimator(path, init, case, folder)
    record.update(control_selection.assess(net, 4, "radius-square", draws))
    if case in trust.REFERENCE:
        verify_original(record, init, case)
    means = [np.mean([t["mean"] for t in record[k]]) for k in ("trials", "delayed")]
    print(f"{case} {init} {means[0]:+.5f} {means[1]:+.5f}", flush=True)
    return record


def settings():
    return {
        "cases": trust.CASES,
        "inits": selection.INITS,
        "bodies": trials.BODIES,
        "families": ring.FAMILIES,
        "lives": selection.LIVES,
        "proposals": "radius-square",
        "calibration": "p0.001",
        "ticks": 4,
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--base", type=Path, default=scale_current.REFERENCE)
    parser.add_argument("--folder", type=Path, default=fit.OUTPUT)
    args = parser.parse_args()
    run(args, [(i, k, args.base, args.folder) for k, i in product(trust.CASES, selection.INITS)], measure, **settings())
