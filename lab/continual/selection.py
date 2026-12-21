"""Cross the most promising training recipes with ways of using recent rewards."""

import json
from itertools import product
from pathlib import Path

from . import (
    balanced,
    context_learning,
    demo,
    diverse_training,
    forecast_training,
    rank_training,
    reached_branches,
    ring,
    screen,
    units,
)
from .run import arguments, run

INITS = tuple(range(340, 346))
LIVES = 4
CASES = {
    "centered": ("original", "ridge", "full-slope"),
    "path": ("original", "ridge", "slope", "full-slope"),
    "four": ("original", "ridge", "tenth", "full-slope"),
    "contrast": ("original", "ridge", "tenth", "full-slope"),
    "future": ("original", "ridge", "slope", "full-slope"),
    "wide": ("original", "ridge", "slope", "full-slope"),
}

EXTRA = {
    "origin": ("slope", "full-slope"),
    "projected": ("slope", "full-slope"),
    "curved": ("slope", "full-slope"),
    "opposite": ("slope", "full-slope"),
    "reach-zero": ("slope", "full-slope"),
    "reach-wide": ("slope", "full-slope"),
    "reach-view": ("slope", "full-slope"),
    "reach-four": ("slope", "full-slope"),
}


HIDDEN = {
    "third": ("future", 1 / 3, True),
    "hidden": ("future", 2 / 3, True),
    "hidden-wide": ("future-wide", 2 / 3, True),
    "hidden-opposite": ("future", 2 / 3, False),
    "all-hidden": ("future", 1.0, True),
}
MIX = {name: ("full-slope", "slope") for name in HIDDEN}


# The p labels are the inference penalty. All of these models still train
# with the original 0.01 regularization, and keep the full slope calibration.
PENALTIES = {
    name: ("p0.003", "p0.001") + (("p0.0003", "p0.0001") if name.startswith("reach-") else ())
    for name in ("reach-zero", "reach-wide", "contrast", "wide", "future")
}


def fit(init, source):
    if source in HIDDEN:
        variant, fraction, zero = HIDDEN[source]
        return reached_branches.fit(init, variant, hidden_fraction=fraction, zero=zero)
    if source in ("centered", "path", "teacher"):
        return screen.fit(init, source)
    if source == "four":
        return forecast_training.fit(init)
    if source == "contrast":
        return rank_training.fit(init, "zero_strong")
    if source in ("future", "wide"):
        return diverse_training.fit(init, "future-wide" if source == "wide" else "future")
    if source in ("origin", "projected", "curved"):
        option = {"origin": "origin", "projected": "future-view-wide", "curved": "future-view"}[source]
        return diverse_training.fit(init, option)
    if source in ("opposite", "reach-zero", "reach-wide", "reach-view"):
        variant = {"reach-wide": "future-wide", "reach-view": "future-view-wide"}.get(source, "future")
        return reached_branches.fit(init, variant, zero=source != "opposite")
    if source == "reach-four":
        return forecast_training.fit(init, reached=True)
    raise ValueError(f"Unknown training method {source!r}")


def configure(net, variant):
    if variant in ("p0.003", "p0.001", "p0.0003", "p0.0001"):
        calibrated = context_learning.calibrate(net, "full-slope")
        calibrated.penalty = float(variant[1:])
        return calibrated
    return net if variant == "original" else context_learning.calibrate(net, variant)


def evaluate(model, seeds, *, bodies=screen.BODIES, create=screen.body):
    """The same model and planning schedule on all tasks. Context starts empty."""
    rows = []
    for name, seed in product(bodies, seeds):
        result = balanced.visit(model, create(name, seed), seed)
        rows.append({"body": name, "seed": seed, **{k: result[k] for k in ("mean", "crashes", "early", "late")}})
    goals = []
    for family, seed in product(ring.FAMILIES, seeds):
        pair = ring.pair(model, "frozen", family, seed)
        switched = units.visit(model, units.UnitBody(family, seed, "original"), seed)
        goals.append(
            {
                "family": family,
                "seed": seed,
                "center": pair["center"]["center"]["late"],
                "ring": pair["ring"]["ring"]["late"],
                "cross": pair["center"]["ring"]["late"],
                "reversal": switched["late"],
            }
        )
    return {"trials": rows, "goals": goals}


def measure(init, source, archives=None, *, penalties=False):
    if init not in INITS:
        raise ValueError("Use selection seeds only")
    model, steps = fit(init, source)
    if archives is not None:
        demo.save(model, Path(archives) / f"{source}-{init}.npz")
    first = 44000 + (init - INITS[0]) * LIVES
    records = []
    cases = PENALTIES if penalties else CASES | EXTRA | MIX
    for variant in cases[source]:
        candidate = configure(model, variant)
        result = evaluate(candidate, range(first, first + LIVES))
        row = {
            "init": init,
            "source": source,
            "variant": variant,
            "updates": steps,
            "parameters": sum(w.size for w in candidate.weights),
            **result,
        }
        records.append(row)
        if archives is not None:
            output = Path(archives) / f"{source}-{variant}-{init}.json"
            tmp = output.with_suffix(".json.part")
            tmp.write_text(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            tmp.replace(output)
    return records


def sensitivity(init, source, archives=None):
    return measure(init, source, archives, penalties=True)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, help="Optional directory for numeric weights and per-fit diagnostics")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--penalties", action="store_true", help="Test less regularization on five short-listed methods")
    phase.add_argument("--mix", action="store_true", help="Hide the locations of some reached training goals")
    phase.add_argument("--extra", action="store_true", help="Run the second set of shortlisted combinations")
    args = parser.parse_args()
    cases = PENALTIES if args.penalties else MIX if args.mix else EXTRA if args.extra else CASES
    jobs = [(i, s, args.archives) for i, s in product(INITS, cases)]
    run(
        args,
        jobs,
        sensitivity if args.penalties else measure,
        flatten=True,
        bodies=screen.BODIES,
        families=ring.FAMILIES,
        lives=LIVES,
        cases=cases,
    )
