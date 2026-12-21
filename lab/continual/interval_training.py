"""Test whether the learned model can recover speed from practice at multiple intervals."""

from itertools import product

import numpy as np

from ..worlds.base import DT
from . import (
    balanced,
    command_interval,
    rank_training,
    reached_branches,
    screen,
    selection,
    transfer_check,
)
from .core import train
from .data import SHAPES
from .run import arguments, run
from .worlds import FAMILIES

CASES = ((2,), (4,), (2, 5), (1, 2, 4, 5), (2, 4, 5, 8))
EVALUATE = (2, 4, 5)
FOLLOW_UP = {(2,): (2,), (4,): (4,), (1, 2, 4, 5): (4, 5)}


def data(init, layout, n, history, times):
    """Select whole training episodes at one rate, stratified by family.

    Simulate the same starts and motors at each interval. For each episode
    keep only one interval, including all its branches. Never splice rates.
    """
    if not times or n % (len(times) * len(FAMILIES)):
        raise ValueError("Expected complete family and interval blocks")
    rng = np.random.default_rng([init, 809, layout])
    per_family = n // len(FAMILIES)
    groups = np.tile(np.arange(len(times)), (len(FAMILIES), per_family // len(times)))
    assignment = rng.permuted(groups, axis=1).ravel()
    result = None
    for i, ticks in enumerate(times):
        labels = reached_branches.labelled(init, layout, n, history, variant="future", ticks=ticks)
        if result is None:
            result = [np.empty_like(x) for x in labels]
        mask = assignment == i
        for to, source in zip(result, labels, strict=True):
            to[mask] = source[mask]
    return rank_training.pack_branches(*result, history, zero=True)


def fit(init, times, *, episodes=4096, epochs=8):
    if episodes < 1 or episodes % len(SHAPES):
        raise ValueError("Expected equal episodes per layout")
    net = balanced.BalancedProbe(init, "motion", True)
    rows = [data(init, i, episodes // len(SHAPES), net.history, times) for i in range(len(SHAPES))]
    steps = train(rank_training.RankLoss(net, 60.0), rows, init, epochs=epochs, batch=32)
    return net, steps


def measure(init, times):
    if init in selection.INITS:
        start = 44000 + (init - selection.INITS[0]) * selection.LIVES
        seeds = range(start, start + selection.LIVES)
        evaluate = FOLLOW_UP[times]
    else:
        seeds = screen.seeds(init)
        evaluate = EVALUATE
    base, updates = fit(init, times)
    net = selection.configure(base, transfer_check.CALIBRATION)
    return [
        {
            "init": init,
            "training": times,
            "updates": updates,
            "ticks": ticks,
            "mode": mode,
            "trials": [
                {"body": name, "seed": seed, **command_interval.visit(net, screen.body(name, seed), seed, ticks, mode)}
                for name, seed in product(screen.BODIES, seeds)
            ],
        }
        for ticks, mode in product(evaluate, ("fixed", "budget"))
        if not (ticks == 5 and mode == "budget")
    ]


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument(
        "--selection", action="store_true", help="Repeat shortlisted timing settings on six selection fits"
    )
    args = parser.parse_args()
    inits, cases = (selection.INITS, tuple(FOLLOW_UP)) if args.selection else (screen.INITS, CASES)
    run(
        args,
        list(product(inits, cases)),
        measure,
        flatten=True,
        cases=cases,
        bodies=screen.BODIES,
        dt=DT,
        duration=command_interval.DURATION,
        lives=screen.LIVES,
    )
