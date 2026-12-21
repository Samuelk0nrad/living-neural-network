"""Confirm one selected displacement objective against the current 80 ms controller."""

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from ..worlds.base import DT
from . import control_check, demo, motion_choice, motion_study, motor_switch, ring
from .command_interval import DURATION
from .run import arguments, run
from .wheel import Wheel

INITS = tuple(range(480, 492))
LIVES = 8
BODIES = (*control_check.BODIES, "wheel")
DELAYS = control_check.DELAYS
CHOSEN = "small16"
PRIMARY = ("effect", "original")
CASES = {
    "effect": (CHOSEN, *control_check.CANDIDATE[1:]),
    "original": ("base", *control_check.CANDIDATE[1:]),
    "neutral": control_check.CASES["neutral"],
}
SOURCE = motion_choice.FOLDER / "data/motion-check.json"


def seeds(init):
    if init not in INITS:
        raise ValueError("Use the designated motion test seeds")
    start = 60000 + (init - INITS[0]) * LIVES
    return range(start, start + LIVES)


def checkpoint(case, init):
    return f"motion-{CASES[case][0]}-{init}.npz"


def fit(init, case, archives):
    seeds(init)
    variant = CASES[case][0]
    net, updates = motion_study.fit(init, variant)
    if updates != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Training budget changed")
    demo.save(net, archives / checkpoint(case, init))
    return {"init": init, "case": case, "variant": variant, "updates": updates}


def body(name, seed):
    return Wheel(seed) if name == "wheel" else control_check.body(name, seed)


def conditions(case):
    return tuple(DELAYS) if case in PRIMARY else ("trials",)


def measure(init, case, archives):
    path = None if case == "neutral" else archives / checkpoint(case, init)
    return control_check.assess(
        init, case, CASES[case], seeds(init), conditions(case), BODIES, body, path, interventions=case in PRIMARY
    )


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    args = parser.parse_args()
    choice, _ = motion_choice.decide(motion_choice.scores(json.loads(motion_choice.SOURCE.read_text())))
    if choice != CHOSEN:
        raise ValueError("Unexpected change to the recorded selection")
    train = SimpleNamespace(jobs=args.jobs, output=args.archives / "training.json")
    run(train, [(i, k, args.archives) for i, k in product(INITS, PRIMARY)], fit)
    run(
        args,
        [(i, k, args.archives) for k, i in product(CASES, INITS)],
        measure,
        inits=INITS,
        cases=CASES,
        bodies=BODIES,
        families=ring.FAMILIES,
        switch_bodies=motor_switch.BODIES,
        lives=LIVES,
        dt=DT,
        duration=DURATION,
        delays=DELAYS,
        chosen=CHOSEN,
    )
