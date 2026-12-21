"""Vary hidden actuation delays in synthetic training and test transfer at fixed elapsed time."""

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
    timing_check,
    transfer_check,
)
from .core import train
from .data import SHAPES
from .run import arguments, run
from .worlds import FAMILIES

# Weights on delays of zero, one and two physics ticks. Stratify separately
# for every layout and family. The controller never receives this draw.
MIXES = {
    "clean": (1, 0, 0),
    "light": (6, 1, 1),
    "mixed": (2, 1, 1),
    "ends": (1, 0, 1),
    "heavy": (1, 1, 2),
    "one": (0, 1, 0),
    "two": (0, 0, 1),
}
CASES = (("clean", 5), *((key, 4) for key in MIXES))


def delays(init, layout, n, variant):
    """Randomize whole episodes with a common rank order across mixtures."""
    if variant not in MIXES:
        raise ValueError("Unknown delay mixture")
    weights = np.array(MIXES[variant])
    block = len(FAMILIES) * weights.sum()
    if n < 1 or n % block:
        raise ValueError("Use full blocks of delays per family")
    ordered = np.repeat(np.arange(len(weights)), weights * (n // block))
    rows = np.broadcast_to(ordered, (len(FAMILIES), len(ordered)))
    return np.random.default_rng([init, 1720, layout]).permuted(rows, axis=1).ravel()


def fit(
    init,
    variant,
    *,
    ticks=4,
    episodes=4096,
    epochs=8,
    batch_factory=rank_training.Batch,
    commands=None,
    objective=rank_training.RankLoss,
):
    """Fit the same two-step predictor, with only the simulated command timing changed."""
    if episodes < 1 or episodes % len(SHAPES):
        raise ValueError("Use equal numbers of episodes for each layout")
    net = balanced.BalancedProbe(init, "motion", True)
    n = episodes // len(SHAPES)
    rows = []
    for layout in range(len(SHAPES)):
        delay_ticks = delays(init, layout, n, variant)
        labels = reached_branches.labelled(
            init,
            layout,
            n,
            net.history,
            variant="future",
            ticks=ticks,
            delay_ticks=delay_ticks,
            batch_factory=batch_factory,
            commands=commands,
        )
        rows.append(rank_training.pack_branches(*labels, net.history, zero=True))
    updates = train(objective(net, 60.0), rows, init, epochs=epochs, batch=32)
    return net, updates


def measure(init, variant, ticks):
    seeds = screen.seeds(init)
    if (variant, ticks) not in CASES:
        raise ValueError("Expected a development case")
    base, updates = fit(init, variant, ticks=ticks)
    model = selection.configure(base, transfer_check.CALIBRATION)
    record = {
        "init": init,
        "variant": variant,
        "ticks": ticks,
        "updates": updates,
        "parameters": sum(w.size for w in model.weights),
    }
    for field in ("trials", "delayed"):
        trials = []
        for name, seed in product(screen.BODIES, seeds):
            body = screen.body(name, seed)
            if field == "delayed":
                body = timing_check.Delay(body)
            score = command_interval.visit(model, body, seed, ticks, "budget")
            trials.append({"body": name, "seed": seed, **score})
        record[field] = trials
    means = [np.mean([trial["mean"] for trial in record[key]]) for key in ("trials", "delayed")]
    print(f"{init} {variant} {ticks} immediate {means[0]:+.5f} delayed {means[1]:+.5f}", flush=True)
    return record


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        [(init, variant, ticks) for init in screen.INITS for variant, ticks in CASES],
        measure,
        variants=MIXES,
        cases=CASES,
        bodies=screen.BODIES,
        lives=screen.LIVES,
        dt=DT,
        duration=command_interval.DURATION,
        delay=timing_check.DELAY,
        calibration=transfer_check.CALIBRATION,
    )
