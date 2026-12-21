"""Confirm one shared controller on new fits, worlds and goals against matched controls."""

from itertools import product
from pathlib import Path

from . import center_path, demo, ring, screen, selection, units
from .lifetime import STEPS
from .run import arguments, run
from .tray import TiltTray

INITS = tuple(range(360, 372))
LIVES = 8
BODIES = (*screen.BODIES, "tray")
FAILURES = ("raw_drone", "cartpole", "quad")
CANDIDATE = "reach-zero"
CALIBRATION = "p0.001"
CASES = {
    CANDIDATE: {"transfer": CALIBRATION, "training": "original", "stronger_penalty": "full-slope"},
    "centered": {"centered": "original", "calibration": CALIBRATION},
    "path": {"path": "original", "calibrated_path": CALIBRATION},
    "future": {"relabel": CALIBRATION},
    "contrast": {"contrast": CALIBRATION},
    "live": {"live": "original"},
    "controls": {"neutral": "zero", "random": "uniform"},
}


def seeds(init):
    if init not in INITS:
        raise ValueError("This runner uses only the reserved confirmation seeds")
    start = 46000 + LIVES * (init - INITS[0])
    return range(start, start + LIVES)


def body(name, seed):
    if name not in BODIES:
        raise ValueError(f"Unknown test mechanism {name!r}")
    return TiltTray(seed) if name == "tray" else screen.body(name, seed)


def controls(init):
    rows = []
    draws = seeds(init)
    fixed = {(name, i): ring.controls(name, i) for name, i in product(ring.FAMILIES, draws)}
    for label, variant in CASES["controls"].items():
        random = label == "random"
        trials = []
        for name, seed in product(BODIES, draws):
            outcome = center_path.reference(body(name, seed), seed, random)
            trials.append({"body": name, "seed": seed, **outcome})
        goals = []
        for (family, seed), pair in fixed.items():
            score = pair[label]
            switched = center_path.reference(units.UnitBody(family, seed, "original"), seed, random)
            goals.append(
                {
                    "family": family,
                    "seed": seed,
                    "center": score["center"]["late"],
                    "ring": score["ring"]["late"],
                    "cross": score["ring"]["late"],
                    "reversal": switched["late"],
                }
            )
        rows.append(
            {
                "init": init,
                "case": label,
                "source": "controls",
                "variant": variant,
                "updates": 0,
                "parameters": 0,
                "trials": trials,
                "goals": goals,
            }
        )
    return rows


def measure(init, source, archives=None):
    draws = seeds(init)
    variants = CASES[source]
    if source == "controls":
        return controls(init)
    if source == "live":
        net, steps = demo.load(centered=True), 0
    else:
        net, steps = selection.fit(init, source)
        if archives is not None:
            demo.save(net, Path(archives) / f"{source}-{init}.npz")
    records = []
    for case, variant in variants.items():
        candidate = selection.configure(net, variant)
        result = selection.evaluate(candidate, draws, bodies=BODIES, create=body)
        records.append(
            {
                "init": init,
                "case": case,
                "source": source,
                "variant": variant,
                "updates": steps,
                "parameters": sum(w.size for w in net.weights),
                **result,
            }
        )
    return records


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, help="Optional directory for all retrained numeric weights")
    args = parser.parse_args()
    jobs = [(i, s, args.archives) for i, s in product(INITS, CASES)]
    run(
        args,
        jobs,
        measure,
        flatten=True,
        bodies=BODIES,
        families=ring.FAMILIES,
        inits=INITS,
        lives=LIVES,
        steps=STEPS,
        cases=CASES,
        live_init=200,
    )
