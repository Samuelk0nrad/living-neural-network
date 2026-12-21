"""Cross additional training on generated experience with local movement corrections."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from . import closed_loop_training as closed
from . import (
    command_scale,
    demo,
    motion_calibration,
    planning_schedule,
    ring,
    screen,
    selection,
    transfer_check,
)
from .run import arguments, run

# Inputs for selection only. All branches begin at the locked transfer checkpoint.
RECIPES = {
    "base": ("immediate", "bias-1.0", "bias-wire", "hybrid-pooled"),
    "random": ("immediate", "bias-1.0"),
    "probe": ("immediate", "bias-1.0", "bias-wire", "hybrid-pooled"),
    "chosen": ("immediate",),
}


def train_more(base, init, archives):
    """Reuse the same generated starts and goals for all continuations."""
    data = closed.experience(base, init)
    result = {"base": (base, 0)}
    for name in RECIPES:
        if name != "base":
            net, extra = closed.tune(base, init, [layout[name] for layout in data])
            result[name] = net, extra
            if archives:
                demo.save(net, Path(archives) / f"{name}-{init}.npz")
    return result


def evaluate(net, init, name, extra, correction, coefficients=None):
    if init not in selection.INITS:
        raise ValueError("This runner uses selection fits only")
    model = selection.configure(net, transfer_check.CALIBRATION)
    first = 44000 + (init - selection.INITS[0]) * selection.LIVES
    seeds = range(first, first + selection.LIVES)

    def visit(net, body, seed, rule):
        if coefficients is None:
            return motion_calibration.visit(net, body, seed, rule)
        return command_scale.visit(net, body, seed, rule, coefficients)

    trials = [
        {"body": body, "seed": seed, **visit(model, screen.body(body, seed), seed, correction)}
        for body, seed in product(screen.BODIES, seeds)
    ]
    targets = [
        planning_schedule.objectives(model, f, seed, correction, evaluate=visit)
        for f, seed in product(ring.FAMILIES, seeds)
    ]
    return {
        "init": init,
        "source": name,
        "correction": correction,
        "extra_updates": extra,
        "trials": trials,
        "goals": targets,
    }


def scales(init, name, source, archives, coefficients):
    if name == "base":
        file = Path(source) / f"{transfer_check.CANDIDATE}-{init}.npz"
    else:
        file = Path(archives) / f"{name}-{init}.npz"
    net = demo.load(file, centered=True)
    return evaluate(net, init, name, 0 if name == "base" else 512, "relJoint-5", coefficients)


def measure(init, source, archives):
    if init not in selection.INITS:
        raise ValueError("This runner uses selection fits only")
    base = demo.load(Path(source) / f"{transfer_check.CANDIDATE}-{init}.npz", centered=True)
    fits = train_more(base, init, archives)
    rows = []
    for name, (fit, extra) in fits.items():
        for correction in RECIPES[name]:
            row = evaluate(fit, init, name, extra, correction)
            rows.append(row)
            if archives:
                Path(archives, f"{name}-{correction}-{init}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
            print(init, name, correction, round(float(np.mean([t["mean"] for t in row["trials"]])), 5), flush=True)
    return rows


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--source", type=Path, default=screen.ROOT / "extra")
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--scales", type=Path, help="Reuse a generated command_scale --middle calibration")
    args = parser.parse_args()
    if args.scales:
        if not args.archives:
            parser.error("--scales needs --archives from the first study")
        coefficients = json.loads(args.scales.read_text())["weights"]["relJoint-5"]
        jobs = [
            (i, name, args.source, args.archives, coefficients)
            for i, name in product(selection.INITS, ("base", "probe"))
        ]
        run(
            args,
            jobs,
            scales,
            coefficients=coefficients,
            bodies=screen.BODIES,
            families=ring.FAMILIES,
            lives=selection.LIVES,
            calibration=transfer_check.CALIBRATION,
        )
    else:
        run(
            args,
            [(i, args.source, args.archives) for i in selection.INITS],
            measure,
            flatten=True,
            cases=RECIPES,
            bodies=screen.BODIES,
            families=ring.FAMILIES,
            lives=selection.LIVES,
            calibration=transfer_check.CALIBRATION,
        )
