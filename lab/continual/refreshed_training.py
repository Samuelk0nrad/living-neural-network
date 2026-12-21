"""Measure whether collecting new practice from the updated network keeps helping."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from . import closed_loop_training as closed
from . import demo, planning_schedule, ring, screen, selection, transfer_check
from .run import arguments, run

ROUNDS = (1, 2, 3, 5)
SOURCES = ("probe", "matched", "random")


def refresh(models, init, generation, *, episodes=closed.EPISODES):
    """Reuse the synthetic worlds, targets and probe commands in the matched control."""
    paths = closed.experience(models["probe"], init, generation=generation, episodes=episodes)
    if "matched" in models:
        seed = closed.training_seed(init, generation)
        for j, layout in enumerate(paths):
            layout["matched"] = closed.matched_random(seed, j, layout["probe"][1], models["matched"].history)
    return {key: closed.tune(net, init, [d[key] for d in paths]) for key, net in models.items()}


def evaluate(net, seeds):
    model = selection.configure(net, transfer_check.CALIBRATION)
    trials = [
        {"body": name, "seed": seed, **planning_schedule.visit(model, screen.body(name, seed), seed, "immediate")}
        for name, seed in product(screen.BODIES, seeds)
    ]
    goals = [planning_schedule.objectives(model, f, seed, "immediate") for f, seed in product(ring.FAMILIES, seeds)]
    return {"trials": trials, "goals": goals}


def measure(init, source, archives):
    if init not in selection.INITS:
        raise ValueError("This runner uses selection fits only")
    base = demo.load(Path(source) / f"{transfer_check.CANDIDATE}-{init}.npz", centered=True)
    first = 44000 + (init - selection.INITS[0]) * selection.LIVES
    seeds = range(first, first + selection.LIVES)
    rows = []
    models = dict.fromkeys(SOURCES, base)
    extra = dict.fromkeys(SOURCES, 0)
    for count in range(1, max(ROUNDS) + 1):
        for name, (model, steps) in refresh(models, init, count - 1).items():
            models[name] = model
            extra[name] += steps
            if count not in ROUNDS or name == "random" and count in (1, 2):
                continue
            row = {
                "init": init,
                "source": name,
                "rounds": count,
                "extra_updates": extra[name],
                **evaluate(model, seeds),
            }
            if archives:
                path = Path(archives) / f"{name}-{count}-{init}.npz"
                demo.save(model, path)
                path.with_suffix(".json").write_text(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            print(init, count, name, round(float(np.mean([t["mean"] for t in row["trials"]])), 5), flush=True)
    return rows


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--source", type=Path, default=screen.ROOT / "extra")
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    run(
        args,
        [(i, args.source, args.archives) for i in selection.INITS],
        measure,
        flatten=True,
        rounds=ROUNDS,
        bodies=screen.BODIES,
        families=ring.FAMILIES,
        lives=selection.LIVES,
        calibration=transfer_check.CALIBRATION,
    )
