"""Live 3D files from the first scheduled seed. Weight loading never needs the training cache."""

import argparse
import json
import shutil
from pathlib import Path

from .. import file_trials
from ..attention import live_files
from . import evaluate, model, study

INIT = study.INITS[0]
HASHES = {
    "original": "35ba82f70c3f6b15ac3024e8a81d15a252d5ec5b84dc5d8581bad173ae301ff4",
    "ridge": "1ff30bd9717efff01731be83cc02aa70be0bd5fd234227e5ee805dc66083e8be",
    "window": "82c717089a037ee178420ee78ccfa0f5d504450ff7f8b36689be3b09a862279b",
    "ridge-window": "422509c68e1e6187f637b83fc347a2ad94ff096b42221d72839b7a8ec39856d7",
    "slope": "15e64e8d9c1b6e300844a38f3286798404269d2e724d9c4c79d3482fbc670d14",
    "ridge-slope": "effa0d88103d0d81bf244eebee8ee35e8e07e7eba5d2425bc1347fbaf7d72400",
    "window-slope": "bfa507a4371328826507ad0c268bf1b7ab9563ec732352fd2e63e51ada0c3224",
    "matched": "2b886446cd9172b1f7e6ac9c9fa0f9743107203ed1c2f0b09a4ad4e937ffef1c",
    "local": "e582ef170991cdf046c7fc9e3fb162e1535141f34ce01a00e326b0f09e1bc61a",
    "cross": "9766fae78f5e3b50e173c22b0d45b3f57b4ea9fee730ba48dc377575fe10103e",
    "matched-local": "d2607b4a2d4b2a387897ef62bf76ecf7148f93349e2d5d8d4fd06b81d64e62fd",
    "matched-cross": "1122d61659da555e0e6fa0cf9ce115815b06c675ad4072876a2557a976bd85b3",
}
LABELS = {
    "original": ("Original · 900", "The baseline learns from the last eight outcomes.", "matched"),
    "ridge": (
        "Lower penalty",
        "The reward fit uses the same smaller penalty during training and deployment.",
        "original",
    ),
    "window": (
        "Adaptive window",
        "The last two rewards teach the model how to mix short and long histories.",
        "original",
    ),
    "ridge-window": ("Window + penalty", "Matches both the live history and the penalty during training.", "original"),
    "slope": (
        "Slope correction",
        "Learns through the live adjustment to the size of the reward correction.",
        "original",
    ),
    "ridge-slope": ("Slope + penalty", "Learns through slope calibration with the lower penalty.", "ridge"),
    "window-slope": ("Window + slope", "Learns through the adaptive history and slope calibration.", "window"),
    "matched": ("Fully matched", "Uses the complete live reward calculation during training.", "original"),
    "local": (
        "Single sensor",
        "Each input modifies only its own reward features. This uses the same number of weights as Cross.",
        "original",
    ),
    "cross": ("Cross-sensor", "Each sensor can change how the network interprets the others.", "local"),
    "matched-local": (
        "Matched · single sensor",
        "Combines the matched reward fit with the single-sensor comparison.",
        "matched",
    ),
    "matched-cross": (
        "Matched · cross-sensor",
        "Combines the matched reward fit with interactions between sensors.",
        "matched-local",
    ),
}
SPECS = {
    "r9-" + k: {
        "label": label,
        "description": f"Training seed {INIT}. {text} All Round 9 models use Adaptive 8/16 here.",
        "file": f"live/{k}-{INIT}.npz",
        "parameters": model.CASES[k].parameters,
        "group": "Round 9 · Reward adaptation" if k in model.ADAPTATION else "Round 9 · Sensor interactions",
        "report": "live.md",
        "reference": "r9-" + ref,
        "adaptive": True,
        "sha256": HASHES[k],
    }
    for k, (label, text, ref) in LABELS.items()
}


def load(key, folder=study.FOLDER):
    spec = SPECS[key]
    file = Path(folder) / spec["file"]
    if file_trials.fingerprint(file) != spec["sha256"]:
        raise ValueError(f"Different weights for {key}")
    net = model.load(file, key.removeprefix("r9-"))
    return live_files.frozen(net, key, spec)


def install(cache, folder=study.FOLDER):
    """Only copy the scheduled examples. Reject another fit even with the same dimensions."""
    for k in model.CASES:
        file = model.path(cache, k, INIT)
        if file_trials.fingerprint(file) != HASHES[k]:
            raise ValueError(f"Different source for {k} at {INIT}")
        dest = folder / SPECS["r9-" + k]["file"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".npz.part")
        shutil.copyfile(file, part)
        part.replace(dest)


def check(folder=study.FOLDER):
    archive = json.loads((folder / "data" / evaluate.SOURCE.name).read_text())
    for field, name in (("training", "role"), ("runs", "case")):
        selected = [r for r in archive[field] if r["init"] == INIT]
        if len(selected) != len(HASHES) or {r[name]: r["sha256"] for r in selected} != HASHES:
            raise ValueError("Live files must match the first scheduled training and driving records")
    for key in SPECS:
        load(key, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", type=Path, help="Install from the specified training cache first")
    args = parser.parse_args()
    if args.copy:
        install(args.copy)
    check()
    print(f"Checked {len(SPECS)} files at seed {INIT}")
