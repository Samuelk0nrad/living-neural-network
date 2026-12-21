"""Confirm the matched proposal budget and test previously unseen motor latency."""

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..worlds.base import DT
from . import (
    center_path,
    command_interval,
    demo,
    interval_training,
    motor_switch,
    practice_check,
    ring,
    selection,
    transfer_check,
    transfer_results,
)
from .run import arguments, run

INITS = tuple(range(420, 432))
LIVES = 8
BODIES = practice_check.BODIES
DELAY = 2
PRIMARY = ("faster", "original")
# Ticks per training action, ticks per live command and menu type.
CASES = {
    "faster": (4, 4, "budget"),
    "original": (5, 5, "budget"),
    "training": (4, 5, "budget"),
    "control": (5, 4, "budget"),
    "wide": (4, 4, "fixed"),
    "neutral": (None, 5, None),
}
SOURCE = transfer_results.FOLDER / "data" / "timing-check.json"


def seeds(init):
    if init not in INITS:
        raise ValueError("This runner uses fresh timing seeds only")
    start = 52000 + (init - INITS[0]) * LIVES
    return range(start, start + LIVES)


class Delay:
    """Apply the tail of each command during the next interval."""

    def __init__(self, body, delay=DELAY):
        if type(delay) is not int or not 1 <= delay <= 3:
            raise ValueError("Expected one to three physics ticks of delay")
        self.delay = delay
        self.body = body
        self.motors = body.motors
        self.pending = np.zeros(self.motors)

    @property
    def observation(self):
        return self.body.observation

    @property
    def crashes(self):
        return self.body.crashes

    def combine(self, first, last, ticks):
        return (first * self.delay + last * (ticks - self.delay)) / ticks

    def step(self, action, *, ticks, on_tick=None):
        if type(ticks) is not int or ticks not in (4, 5):
            raise ValueError("Expected a complete 80 or 100 ms control interval")
        record = {"on_tick": on_tick} if on_tick is not None else {}
        first = self.body.step(self.pending, ticks=self.delay, **record)
        last = self.body.step(action, ticks=ticks - self.delay, **record)
        self.pending = action.copy()
        return self.combine(first, last, ticks)


def checkpoint(init, ticks):
    return f"interval-{ticks}-{init}.npz"


def fit(init, ticks, archives):
    seeds(init)
    if ticks not in (4, 5):
        raise ValueError("Unknown training interval")
    net, updates = interval_training.fit(init, (ticks,))
    if updates != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Training budget changed")
    demo.save(net, archives / checkpoint(init, ticks))
    return {"init": init, "ticks": ticks, "updates": updates}


def measure(init, case, archives):
    period, ticks, mode = CASES[case]
    draws = seeds(init)
    net = None
    if period:
        base = demo.load(archives / checkpoint(init, period), centered=True)
        net = selection.configure(base, transfer_check.CALIBRATION)

    def visit(name, seed, delayed=False):
        body = practice_check.body(name, seed)
        if delayed:
            body = Delay(body)
        values = (
            command_interval.visit(net, body, seed, ticks, mode)
            if period
            else dict(center_path.reference(body, seed, False), decisions=200, proposals=0)
        )
        return {"body": name, "seed": seed, **values}

    record = {
        "init": init,
        "case": case,
        "trials": [visit(n, i) for n, i in product(BODIES, draws)],
    }
    if case in PRIMARY:
        from . import timed_goals

        record["delayed"] = [visit(n, i, True) for n, i in product(BODIES, draws)]
        record["goals"] = [timed_goals.objectives(net, f, i, ticks) for f, i in product(ring.FAMILIES, draws)]
        record["moving"] = [timed_goals.moving(net, i, ticks) for i in draws]
        record["switches"] = [timed_goals.switched(net, n, i, ticks) for n, i in product(motor_switch.BODIES, draws)]
    (archives / f"{case}-{init}.json").write_text(json.dumps(record, allow_nan=False) + "\n")
    return record


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--train-only", action="store_true", help="Only train and save the paired checkpoints")
    phase.add_argument("--reuse", action="store_true", help="Re-evaluate previously trained checkpoints")
    args = parser.parse_args()
    if not args.reuse:
        train = SimpleNamespace(jobs=args.jobs, output=args.archives / "training.json")
        run(train, [(i, t, args.archives) for i, t in product(INITS, (4, 5))], fit)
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
            duration=command_interval.DURATION,
            delay=DELAY,
            calibration=transfer_check.CALIBRATION,
        )
