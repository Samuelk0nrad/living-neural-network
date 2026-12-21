"""Audit the two fixed viewer checkpoints on 96 paired starts, independently of model selection."""

from functools import partial
from itertools import product

from . import (
    control_check,
    control_selection,
    demo,
    latency_check,
    planning_check,
    practice_check,
    selection,
    transfer_check,
    transfer_results,
)
from .run import arguments, run
from .tanks import Tanks

SEEDS = range(58000, 58096)
BODIES = control_check.BODIES
CASES = {
    "candidate": (control_check.checkpoint("ends", control_check.INITS[0]), control_check.CANDIDATE),
    "immediate": (f"{transfer_check.CANDIDATE}-{planning_check.INITS[0]}.npz", control_check.ORIGINAL),
}
CONDITIONS = ("trials", "delayed")
SOURCE = transfer_results.FOLDER / "data" / "checkpoint-trials.json"


def measure(seed):
    if seed not in SEEDS:
        raise ValueError("Use the designated checkpoint comparison starts")
    result = {"seed": seed}
    for case, (file, (_, ticks, calibration, mode)) in CASES.items():
        base = demo.load(transfer_results.FOLDER / file, centered=True)
        net = selection.configure(base, calibration)
        choices = partial(control_selection.transform, mode=mode)
        rows = result[case] = {k: [] for k in CONDITIONS}
        for key, name in product(CONDITIONS, BODIES):
            body = Tanks(seed) if name == "tanks" else practice_check.body(name, seed)
            rows[key].append(latency_check.rollout(net, body, name, seed, key, ticks, transform=choices))
    return result


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, [(i,) for i in SEEDS], measure, seeds=list(SEEDS), bodies=BODIES, cases=CASES, conditions=CONDITIONS)
