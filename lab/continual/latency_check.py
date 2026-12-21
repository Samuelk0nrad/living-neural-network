"""Confirm variable delays, constant delays and two clean controls on fresh fits."""

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from ..worlds.base import DT
from . import (
    center_path,
    command_interval,
    demo,
    latency_training,
    motor_switch,
    practice_check,
    ring,
    selection,
    timed_goals,
    timing_check,
    transfer_check,
    transfer_results,
)
from .run import arguments, run

INITS = tuple(range(440, 452))
LIVES = 8
BODIES = timing_check.BODIES
PRIMARY = ("variable", "original")
CASES = {
    "variable": ("ends", 4),
    "original": ("clean", 5),
    "fast": ("clean", 4),
    "constant": ("one", 4),
    "joint": ("two", 5),
    "neutral": (None, 5),
}
DELAYS = {"trials": 0, "delayed": 2, "long": 3, "change": 3}
SOURCE = transfer_results.FOLDER / "data" / "latency-check.json"


def seeds(init):
    if init not in INITS:
        raise ValueError("This runner uses fresh latency seeds only")
    start = 54000 + (init - INITS[0]) * LIVES
    return range(start, start + LIVES)


def checkpoint(case, init):
    return f"latency-{case}-{init}.npz"


def fit(init, case, archives):
    seeds(init)
    variant, ticks = CASES[case]
    net, updates = latency_training.fit(init, variant, ticks=ticks)
    if updates != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Training budget changed")
    demo.save(net, archives / checkpoint(case, init))
    return {"init": init, "case": case, "updates": updates}


class Onset(timing_check.Delay):
    """Add an unseen 60 ms lag at 10 s, continuing the last command across the boundary."""

    def __init__(self, body):
        super().__init__(body, DELAYS["change"])
        self.elapsed = 0

    @property
    def active(self):
        return self.elapsed >= command_interval.DURATION // 2

    def step(self, action, *, ticks, on_tick=None):
        delayed = self.active
        self.elapsed += ticks
        if delayed:
            return super().step(action, ticks=ticks, on_tick=on_tick)
        self.pending = action.copy()
        return self.body.step(action, ticks=ticks, on_tick=on_tick)


def conditions(case):
    if case == "neutral":
        return ("trials",)
    if case == "joint":
        return ("trials", "delayed")
    return tuple(DELAYS)


def rollout(net, body, name, seed, key, ticks, *, transform=None):
    """Drive one mechanism at a fixed interval. A missing model always requests zero."""
    if key == "change":
        body = Onset(body)
    elif DELAYS[key]:
        body = timing_check.Delay(body, DELAYS[key])
    if net is None:
        stats = dict(center_path.reference(body, seed, False), decisions=200, proposals=0)
    else:
        stats = command_interval.visit(net, body, seed, ticks, "budget", transform=transform)
    return {"body": name, "seed": seed, **stats}


def visit(net, case, name, seed, key):
    if (case == "neutral") != (net is None):
        raise ValueError("Expected the selected controller")
    return rollout(net, practice_check.body(name, seed), name, seed, key, CASES[case][1])


def interventions(row, net, ticks, draws, *, transform=None):
    row["goals"] = [
        timed_goals.objectives(net, f, i, ticks, transform=transform) for f, i in product(ring.FAMILIES, draws)
    ]
    row["moving"] = [timed_goals.moving(net, i, ticks, transform=transform) for i in draws]
    row["switches"] = [
        timed_goals.switched(net, n, i, ticks, transform=transform) for n, i in product(motor_switch.BODIES, draws)
    ]


def measure(init, case, archives, resume=False):
    draws = seeds(init)
    path = archives / f"{case}-{init}.json"
    if resume and path.is_file():
        return json.loads(path.read_text())
    _, ticks = CASES[case]
    net = None
    if case != "neutral":
        base = demo.load(archives / checkpoint(case, init), centered=True)
        net = selection.configure(base, transfer_check.CALIBRATION)
    row = {"init": init, "case": case}
    for key in conditions(case):
        row[key] = [visit(net, case, name, i, key) for name, i in product(BODIES, draws)]
    if case in PRIMARY:
        interventions(row, net, ticks, draws)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(path)
    return row


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--train-only", action="store_true", help="Save the 60 numeric checkpoints")
    phase.add_argument("--reuse", action="store_true", help="Use existing weights but recompute all trials")
    phase.add_argument(
        "--resume", action="store_true", help="Reuse weights and finished trials in this run's private archive"
    )
    args = parser.parse_args()
    if not (args.reuse or args.resume):
        settings = SimpleNamespace(jobs=args.jobs, output=args.archives / "training.json")
        run(settings, [(i, k, args.archives) for i, k in product(INITS, CASES) if k != "neutral"], fit)
    if not args.train_only:
        run(
            args,
            [(i, k, args.archives, args.resume) for k, i in product(CASES, INITS)],
            measure,
            inits=INITS,
            cases=CASES,
            bodies=BODIES,
            families=ring.FAMILIES,
            switch_bodies=motor_switch.BODIES,
            lives=LIVES,
            dt=DT,
            duration=command_interval.DURATION,
            delays=DELAYS,
            calibration=transfer_check.CALIBRATION,
        )
