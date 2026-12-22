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
REPLICAS = {
    "original": ("Original · 980", "Original training, paired with the correction-only test.", "fit-cross"),
    "fit-local": ("Fit local", "Only the correction changes. Each sensor modifies its own features.", "fit-cross"),
    "fit-cross": ("Fit cross", "Other sensors influence only the temporary reward correction.", "original"),
}
SELECTION = {
    "original": ("Original · 960", "Original training, paired with the sensor weighting test.", "fit-select"),
    "fit-self": ("Fit self", "The correction projects just one reading at a time.", "fit-uniform"),
    "fit-uniform": ("Fit uniform", "Each reading uses the average of all other projected readings.", "original"),
    "fit-select": ("Fit select", "Each reading learns which other readings matter for the correction.", "fit-uniform"),
}
FOLLOWUP_HASHES = {
    "replication": {
        "original": "6bd74a4a9477af57a3fd4ca1cd5c51c95aee7a6d9641a4d9f30a9a87ca373b51",
        "fit-local": "2a9f81b870dbb9cb5a7d55e79d7714b36630923b52b11b7d83511113467748c6",
        "fit-cross": "e0da828662142843f9341db35e5b04dc6bd4840554f2ab6ac2c7e53778c77103",
    },
    "selection": {
        "original": "6437bb5a99e89fe4f816da8bedf229d3819a4f50d3b903c6b5105db4458a0109",
        "fit-self": "a713bcce7771eaa3ca0dc793c0036de67522872ce7af99378577eae1a1b2c05b",
        "fit-uniform": "2c750df1f5797da74b2b0a881d9f21048cc85c21fd834314876b5491fd1adcb7",
        "fit-select": "7012e074f04c5523be14e591fcf814743b061015a383f0f974f81fa3ff39684d",
    },
}
SETS = {"adaptation": LABELS, "replication": REPLICAS, "selection": SELECTION}


def key_for(cohort, case):
    if case not in SETS.get(cohort, {}):
        return None
    init = study.COHORTS[cohort][1][0]
    return "r9-" + case if cohort == "adaptation" else f"r9-{init}-{case}"


def specs(cohort):
    init = study.COHORTS[cohort][1][0]
    hashes = HASHES if cohort == "adaptation" else FOLLOWUP_HASHES[cohort]
    items = {}
    for case, (label, text, ref) in SETS[cohort].items():
        group = {
            "adaptation": "Reward adaptation" if case in model.ADAPTATION else "Sensor interactions",
            "replication": "Correction repeat",
            "selection": "Sensor weighting",
        }[cohort]
        items[key_for(cohort, case)] = {
            "label": label,
            "description": f"Training seed {init}. {text} All Round 9 models use Adaptive 8/16 here.",
            "file": f"live/{case}-{init}.npz",
            "parameters": model.RECIPES[case].parameters,
            "group": "Round 9 · " + group,
            "report": "live.md",
            "reference": key_for(cohort, ref),
            "adaptive": True,
            "sha256": hashes[case],
            "case": case,
            "cohort": cohort,
            "init": init,
        }
    return items


SPECS = {k: spec for name in SETS for k, spec in specs(name).items()}


def load(key, folder=study.FOLDER):
    spec = SPECS[key]
    file = Path(folder) / spec["file"]
    if file_trials.fingerprint(file) != spec["sha256"]:
        raise ValueError(f"Different weights for {key}")
    net = model.load(file, spec["case"])
    return live_files.frozen(net, key, spec)


def install(cache, folder=study.FOLDER, *, cohort="adaptation"):
    """Only copy the scheduled examples. Reject another fit even with the same dimensions."""
    sources = {}
    for spec in specs(cohort).values():
        file = model.path(cache, spec["case"], spec["init"])
        if file_trials.fingerprint(file) != spec["sha256"]:
            raise ValueError(f"Different source for {spec['file']}")
        sources[folder / spec["file"]] = file
    for dest, file in sources.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".npz.part")
        shutil.copyfile(file, part)
        part.replace(dest)


def check(folder=study.FOLDER):
    for cohort, roles in SETS.items():
        p = evaluate.Protocol(cohort, "original")
        archive = json.loads((folder / "data" / p.source.name).read_text())
        expected = {key: SPECS[key_for(cohort, key)]["sha256"] for key in roles}
        for field, name in (("training", "role"), ("runs", "case")):
            selected = [r for r in archive[field] if r["init"] == p.INITS[0] and r[name] in roles]
            if len(selected) != len(expected) or {r[name]: r["sha256"] for r in selected} != expected:
                raise ValueError("Live files must match the first scheduled training and driving records")
    for key in SPECS:
        load(key, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", type=Path, help="Install from the specified training cache first")
    parser.add_argument("--cohort", choices=SETS, default="adaptation")
    args = parser.parse_args()
    if args.copy:
        install(args.copy, cohort=args.cohort)
    check()
    print(f"Checked {len(SPECS)} files at the first scheduled seeds")
