"""Confirm one reward history estimator against two fixed controllers on independent starts."""

import json
from itertools import product

from . import (
    adaptive_choice,
    adaptive_reward,
    demo,
    file_results,
    file_trials,
    motion_check,
    ring,
    selection,
)
from .run import arguments, run

CHOSEN = "last16-check2"
INIT = 341
SEEDS = tuple(range(66000, 66096))
CASES = {"adaptive": (INIT, CHOSEN), "selected": (INIT, "fixed8"), "candidate": (file_trials.CURRENT, "fixed8")}
BODIES = motion_check.BODIES
SOURCE = adaptive_reward.SOURCE.with_name("adaptive-check.json")


def validate_choices():
    if file_results.choose(json.loads(file_trials.SOURCE.read_text()))[0] != INIT:
        raise ValueError("Unexpected checkpoint")
    if adaptive_choice.summarize(json.loads(adaptive_reward.SOURCE.read_text()))[0] != CHOSEN:
        raise ValueError("The chosen history does not match the recorded selection")


def measure(seed, case):
    if seed not in SEEDS or case not in CASES:
        raise ValueError("Use only the nominated settings and independent starts")
    init, setting = CASES[case]
    file, (_, ticks, calibration, mode) = file_trials.FILES[init]
    path = file_trials.FOLDER / file
    base = demo.load(path, centered=True)
    net = selection.configure(base, calibration) if setting == "fixed8" else adaptive_reward.configure(base, setting)
    return {
        "seed": seed,
        "case": case,
        "init": init,
        "sha256": file_trials.fingerprint(path),
        **file_trials.measurements(seed, net, ticks, mode, BODIES),
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    validate_choices()
    run(
        args,
        list(product(SEEDS, CASES)),
        measure,
        seeds=SEEDS,
        bodies=BODIES,
        cases=CASES,
        families=ring.FAMILIES,
        conditions=file_trials.TIMINGS,
    )
