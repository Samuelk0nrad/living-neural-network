"""Test practice on the model's own trajectories against matched random histories."""

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import (
    center_path,
    command_scale,
    demo,
    motor_switch,
    planning_check,
    planning_schedule,
    refreshed_training,
    ring,
    selection,
    transfer_check,
    transfer_results,
)
from .crane import Crane
from .lifetime import STEPS
from .run import arguments, run

INITS = tuple(range(400, 412))
LIVES = 8
CASES = ("practice", "base", "matched", "random", "cautious", "neutral")
BODIES = (*transfer_check.BODIES, "crane")
SOURCE = transfer_results.FOLDER / "data" / "practice-check.json"
RULE = "relJoint-5"


def coefficients():
    return json.loads((SOURCE.parent / "scale-selection.json").read_text())["coefficients"]


def seeds(init):
    if init not in INITS:
        raise ValueError("This runner uses fresh practice seeds only")
    start = 50000 + (init - INITS[0]) * LIVES
    return range(start, start + LIVES)


def fit(init, archives):
    seeds(init)
    base, updates = selection.fit(init, transfer_check.CANDIDATE)
    demo.save(base, archives / f"base-{init}.npz")
    results = refreshed_training.refresh(dict.fromkeys(refreshed_training.SOURCES, base), init, 0)
    for name, (model, extra) in results.items():
        key = "practice" if name == "probe" else name
        if extra != 512 or updates != 8192 or sum(w.size for w in model.weights) != 4058:
            raise ValueError("Training budget changed")
        demo.save(model, archives / f"{key}-{init}.npz")
    return {"init": init, "updates": updates, "extra": extra}


def body(name, seed):
    return Crane(seed) if name == "crane" else transfer_check.body(name, seed)


def visit(net, world, seed, case):
    if case == "neutral":
        return center_path.reference(world, seed, False)
    if case == "cautious":
        scores = command_scale.visit(net, world, seed, RULE, coefficients())
        return {k: scores[k] for k in ("early", "mean", "late", "crashes")}
    return planning_schedule.visit(net, world, seed, "immediate")


def switched(net, name, seed, case):
    """The actions up to the hidden sign change must yield identical evidence."""
    values = []
    for policy in ("unchanged", "midpoint"):
        cable = motor_switch.Cable(body(name, seed), policy)
        cable.motors = cable.body.motors
        visit(net, cable, seed, case)
        values.append(cable.scores)
    cut = STEPS // 2
    steady, flip = values
    if steady[:cut] != flip[:cut]:
        raise ValueError("Unequal histories before a motor switch")
    return {
        "seed": seed,
        "body": name,
        "early": float(np.mean(flip[cut : cut + 20])),
        "late": float(np.mean(flip[cut:])),
        "steady_early": float(np.mean(steady[cut : cut + 20])),
        "steady_late": float(np.mean(steady[cut:])),
    }


def measure(init, case, archives):
    draws = seeds(init)
    source = "base" if case == "cautious" else case
    model = None
    if case != "neutral":
        base = demo.load(archives / f"{source}-{init}.npz", centered=True)
        model = selection.configure(base, transfer_check.CALIBRATION)
    trials = [{"body": name, "seed": i, **visit(model, body(name, i), i, case)} for name, i in product(BODIES, draws)]
    record = {"case": case, "init": init, "trials": trials}
    if model is not None:
        record["goals"] = [
            planning_schedule.objectives(model, f, i, case, evaluate=visit) for f, i in product(ring.FAMILIES, draws)
        ]
        record["moving"] = [planning_check.moving(model, i, case, evaluate=visit) for i in draws]
        record["switches"] = [switched(model, name, i, case) for name, i in product(motor_switch.BODIES, draws)]
    (archives / f"{case}-{init}.json").write_text(json.dumps(record, allow_nan=False) + "\n")
    return record


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--reuse", action="store_true", help="Re-evaluate already trained practice checkpoints")
    args = parser.parse_args()
    if not args.reuse:
        train = SimpleNamespace(jobs=args.jobs, output=args.archives / "training.json")
        run(train, [(i, args.archives) for i in INITS], fit)
    run(
        args,
        [(i, k, args.archives) for i, k in product(INITS, CASES)],
        measure,
        inits=INITS,
        bodies=BODIES,
        families=ring.FAMILIES,
        switch_bodies=motor_switch.BODIES,
        cases=CASES,
        lives=LIVES,
        steps=STEPS,
        calibration=transfer_check.CALIBRATION,
        rule=RULE,
        coefficients=coefficients(),
    )
