"""Test one adaptive reward estimator on fresh training runs with shared weights within every pair."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

from ..worlds.base import DT
from . import (
    adaptive_check,
    adaptive_reward,
    control_check,
    demo,
    file_trials,
    latency_training,
    motion_check,
    motor_switch,
    ring,
    selection,
)
from .command_interval import DURATION
from .run import arguments, run

INITS = tuple(range(520, 532))
LIVES = 8
BODIES = motion_check.BODIES
DELAYS = motion_check.DELAYS
CHOSEN = adaptive_check.CHOSEN
PRIMARY = ("adaptive", "original")
CASES = {
    "adaptive": ("ends", 4, CHOSEN, "radius-square"),
    "original": control_check.CANDIDATE,
    "neutral": control_check.CASES["neutral"],
}
SOURCE = adaptive_check.SOURCE.with_name("history-check.json")


def seeds(init):
    if init not in INITS:
        raise ValueError("Use only the reserved training seeds")
    start = 68000 + (init - INITS[0]) * LIVES
    return range(start, start + LIVES)


def checkpoint(init):
    return f"history-ends-{init}.npz"


def fit(init, archives):
    seeds(init)
    net, updates = latency_training.fit(init, "ends", ticks=4)
    if updates != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Training budget changed")
    path = archives / checkpoint(init)
    demo.save(net, path)
    return {"init": init, "sha256": file_trials.fingerprint(path), "updates": updates}


def conditions(case):
    return tuple(DELAYS) if case in PRIMARY else ("trials",)


def measure(init, case, archives):
    path = None if case == "neutral" else archives / checkpoint(init)
    row = control_check.assess(
        init,
        case,
        CASES[case],
        seeds(init),
        conditions(case),
        BODIES,
        motion_check.body,
        path,
        interventions=case in PRIMARY,
        configure=adaptive_reward.configure if case == "adaptive" else selection.configure,
    )
    row["sha256"] = file_trials.fingerprint(path) if path else None
    return row


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    args = parser.parse_args()
    adaptive_check.validate_choices()
    training = SimpleNamespace(jobs=args.jobs, output=args.archives / "training.json")
    run(training, [(i, args.archives) for i in INITS], fit)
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
