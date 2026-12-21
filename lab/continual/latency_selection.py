"""Shortlist mixed-delay pretraining at matched budgets before a new generalization test."""

from itertools import product
from pathlib import Path

from ..worlds.base import DT
from . import (
    command_interval,
    demo,
    latency_training,
    screen,
    selection,
    timing_check,
    transfer_check,
)
from .run import arguments, run

# No 60 ms delay or changes partway through a visit in this development step.
# Control both the original and the faster loop, including with clean training.
CASES = tuple(product(("clean", "mixed", "ends", "heavy", "light", "one", "two"), (4, 5)))


def seeds(init):
    if init not in selection.INITS:
        raise ValueError("This runner uses selection seeds only")
    start = 44000 + (init - selection.INITS[0]) * selection.LIVES
    return range(start, start + selection.LIVES)


def evaluate(init, variant, ticks, archives, reuse=False):
    draws = seeds(init)
    if (variant, ticks) not in CASES:
        raise ValueError("Unknown training distribution")
    path = archives / f"{variant}-{ticks}-{init}.npz" if archives else None
    if reuse and path and path.is_file():
        base = demo.load(path, centered=True)
        updates = 8192
    else:
        base, updates = latency_training.fit(init, variant, ticks=ticks)
        if path:
            demo.save(base, path)
    net = selection.configure(base, transfer_check.CALIBRATION)
    row = {"init": init, "variant": variant, "ticks": ticks, "updates": updates}
    for key in ("trials", "delayed"):
        samples = []
        for name, seed in product(screen.BODIES, draws):
            body = screen.body(name, seed)
            if key == "delayed":
                body = timing_check.Delay(body)
            result = command_interval.visit(net, body, seed, ticks, "budget")
            samples.append({"body": name, "seed": seed, **result})
        row[key] = samples
    return row


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path)
    parser.add_argument(
        "--resume", action="store_true", help="Re-evaluate existing selection checkpoints and train missing ones"
    )
    args = parser.parse_args()
    if args.resume and not args.archives:
        parser.error("--resume requires --archives")
    run(
        args,
        [(i, v, t, args.archives, args.resume) for (v, t), i in product(CASES, selection.INITS)],
        evaluate,
        variants=latency_training.MIXES,
        cases=CASES,
        bodies=screen.BODIES,
        lives=selection.LIVES,
        dt=DT,
        duration=command_interval.DURATION,
        delay=timing_check.DELAY,
        calibration=transfer_check.CALIBRATION,
    )
