"""Evaluate the same fixed controller files on common validation starts, then on separate unseen starts."""

import hashlib
import json
from functools import partial
from itertools import product
from pathlib import Path

from . import (
    checkpoint_trials,
    control_check,
    control_selection,
    demo,
    latency_check,
    motion_check,
    ring,
    screen,
    selection,
    timed_goals,
    transfer_results,
)
from .run import arguments, run

DEVELOPMENT = tuple(range(61000, 61016))
FRESH = tuple(range(62000, 62096))
FOLDER = transfer_results.FOLDER
SOURCE = FOLDER / "data/file-selection.json"
CONFIRMATION = FOLDER / "data/file-confirmation.json"
CURRENT = 460
PREVIOUS = 380
TIMINGS = ("trials", "delayed")
FILES = {
    **{i: (f"ends-4-{i}.npz", control_check.CANDIDATE) for i in selection.INITS},
    CURRENT: checkpoint_trials.CASES["candidate"],
    PREVIOUS: checkpoint_trials.CASES["immediate"],
}


def design(chosen=None):
    if chosen is None:
        return DEVELOPMENT, screen.BODIES, (*selection.INITS, CURRENT)
    if chosen not in selection.INITS:
        raise ValueError("Choose only among the six development files")
    return FRESH, motion_check.BODIES, (chosen, CURRENT, PREVIOUS)


def source(init, archives, *, fresh):
    folder = FOLDER if fresh or init in (CURRENT, PREVIOUS) else archives
    return folder / FILES[init][0]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(seed, init, archives, chosen):
    seeds, bodies, cases = design(chosen)
    if seed not in seeds or init not in cases:
        raise ValueError("Use the designated files and matched starts")
    path = source(init, archives, fresh=chosen is not None)
    _, ticks, calibration, mode = FILES[init][1]
    model = selection.configure(demo.load(path, centered=True), calibration)
    return {"seed": seed, "init": init, "sha256": fingerprint(path), **measurements(seed, model, ticks, mode, bodies)}


def measurements(seed, model, ticks, mode, bodies):
    """Measure a fixed controller at both timings and with changed goals."""
    transform = partial(control_selection.transform, mode=mode)
    row = {}
    for timing in TIMINGS:
        row[timing] = [
            latency_check.rollout(model, motion_check.body(name, seed), name, seed, timing, ticks, transform=transform)
            for name in bodies
        ]
    row["goals"] = [timed_goals.objectives(model, family, seed, ticks, transform=transform) for family in ring.FAMILIES]
    row["moving"] = timed_goals.moving(model, seed, ticks, transform=transform)
    return row


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=screen.ROOT / "latency-selection")
    parser.add_argument("--confirm", action="store_true", help="Use the committed selection record and released files")
    args = parser.parse_args()
    chosen = None
    if args.confirm:
        from .file_results import choose

        chosen = choose(json.loads(SOURCE.read_text()))[0]
    starts, bodies, cases = design(chosen)
    run(
        args,
        [(i, k, args.archives, chosen) for i, k in product(starts, cases)],
        measure,
        seeds=starts,
        bodies=bodies,
        files={i: FILES[i] for i in cases},
        families=ring.FAMILIES,
        conditions=TIMINGS,
    )
