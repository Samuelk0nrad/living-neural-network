"""Confirm a single jointly selected policy without sharing the new tank task with selection."""

import json
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from ..worlds.base import DT
from . import (
    control_choice,
    control_selection,
    demo,
    latency_check,
    latency_training,
    motor_switch,
    practice_check,
    ring,
    selection,
    transfer_results,
)
from .command_interval import DURATION
from .run import arguments, run
from .tanks import Tanks

INITS = tuple(range(460, 472))
LIVES = 8
BODIES = (*practice_check.BODIES, "tanks")
SOURCE = transfer_results.FOLDER / "data" / "control-check.json"
DELAYS = latency_check.DELAYS
CHOSEN = "p0.001/radius-square"
CANDIDATE = control_selection.CASES[CHOSEN]
ORIGINAL = control_selection.CASES["original"]
PARENT = control_selection.CASES[control_choice.PARENT]
TRAIN = {"ends": 4, "clean": 5}
CASES = {"candidate": CANDIDATE, "original": ORIGINAL, "parent": PARENT}
PRIMARY = tuple(CASES)
CASES["neutral"] = (None, 5, None, None)


def seeds(init):
    if init not in INITS:
        raise ValueError("Use only the reserved control test seeds")
    start = 56000 + (init - INITS[0]) * LIVES
    return range(start, start + LIVES)


def checkpoint(family, init):
    return f"control-{family}-{init}.npz"


def fit(init, family, archives):
    seeds(init)
    net, updates = latency_training.fit(init, family, ticks=TRAIN[family])
    if updates != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Training budget changed")
    demo.save(net, archives / checkpoint(family, init))
    return {"init": init, "family": family, "updates": updates}


def conditions(case):
    if case == "neutral":
        return ("trials",)
    if case in ("candidate", "original"):
        return tuple(DELAYS)
    return ("trials", "delayed")


def body(name, seed):
    return Tanks(seed) if name == "tanks" else practice_check.body(name, seed)


def assess(
    init, case, recipe, draws, scenarios, mechanisms, make, path, *, interventions, configure=selection.configure
):
    """Run the same action, feedback and delay tests for paired training studies."""
    net = configure(demo.load(path, centered=True), recipe[2]) if path is not None else None
    return assess_model(init, case, recipe, draws, scenarios, mechanisms, make, net, interventions=interventions)


def assess_model(init, case, recipe, draws, scenarios, mechanisms, make, net, *, interventions):
    """Keep the simulator and every intervention identical for other predictor shapes."""
    _, ticks, _, mode = recipe
    choices = partial(control_selection.transform, mode=mode) if net is not None else None
    row = {"init": init, "case": case, "recipe": recipe}
    for key in scenarios:
        row[key] = [
            latency_check.rollout(net, make(name, seed), name, seed, key, ticks, transform=choices)
            for name, seed in product(mechanisms, draws)
        ]
    if interventions:
        latency_check.interventions(row, net, ticks, draws, transform=choices)
    return row


def measure(init, case, archives):
    draws = seeds(init)
    family = CASES[case][0]
    path = archives / f"{case}-{init}.json"
    weights = None if case == "neutral" else archives / checkpoint(family, init)
    row = assess(init, case, CASES[case], draws, conditions(case), BODIES, body, weights, interventions=case in PRIMARY)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(path)
    return row


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--train-only", action="store_true")
    phase.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    choice, _ = control_choice.decide(control_choice.scores(json.loads(control_choice.SOURCE.read_text())))
    if choice != CHOSEN:
        raise ValueError("Selection record differs from the locked candidate")
    if not args.reuse:
        settings = SimpleNamespace(jobs=args.jobs, output=args.archives / "training.json")
        run(settings, [(i, k, args.archives) for i, k in product(INITS, TRAIN)], fit)
    if not args.train_only:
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
