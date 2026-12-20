"""Probe whether a frozen predictor uses recent motion to distinguish hidden command delays."""

from copy import deepcopy

import numpy as np

from ..transfer import TICKS
from ..transfer.evaluate import rmse
from ..transfer.generate import TRAIN_DELAYS, generate
from ..transfer.heldout import Trial
from ..transfer.train import BATCH, STEPS
from ..worlds.arm import LAG
from ..worlds.base import DT
from .core import advance, train, transitions
from .ports import PortPredictor
from .run import arguments, run

INITS = range(210, 216)
CASES = ("fixed", "varied")
ARMS = ("arm", "delayed_arm")
LENGTHS = (0, 2, 4, 8)
EPISODES, EPOCHS, HISTORY, WIDTH = 4096, 8, 8, 48
TRIALS, PROBES = 8, 32


def training_data(seed, case, episodes):
    """The generator samples delays only after every shared random draw."""
    if case not in CASES:
        raise ValueError(f"Unknown training delay {case!r}")
    rng = np.random.default_rng([seed, 1])
    observations, actions = generate(rng, episodes, STEPS, randomized=True, vary_delay=case == "varied")
    return transitions(observations, actions, HISTORY)


def fit(seed, *, episodes=EPISODES, epochs=EPOCHS):
    models = {}
    for case in CASES:
        model = PortPredictor(seed, history=HISTORY, width=WIDTH)
        data = training_data(seed, case, episodes)
        steps = train(model, [data], seed, epochs=epochs, batch=BATCH)
        models[case] = model, steps
    return models


def draws(seed, count, *, matched):
    """Use one opening and probe per draw for both arms and both training conditions."""
    if count < 1:
        raise ValueError("Need at least one probe")
    rng = np.random.default_rng([seed, 851, int(matched)])
    if matched:
        # Evaluator only. After one decision the joint speed retains fraction a.
        # Bring it to zero on command seven so an initial or final idle command
        # leaves both arms at the same pose, with no pending movement.
        a = (1 - DT / LAG) ** TICKS
        opening = np.zeros((count, HISTORY, 2))
        opening[:, :-2] = rng.uniform(-0.6, 0.6, (count, HISTORY - 2, 2))
        weights = a ** np.arange(HISTORY - 2, 0, -1)
        opening[:, -2] = -(weights @ opening[:, :-2])
    else:
        opening = rng.uniform(-1, 1, (count, HISTORY, 2))
    return opening, rng.uniform(-1, 1, (count, 2))


def replay(start, commands):
    """Record the complete opening on an independent copy before either probe is sent."""
    trial = deepcopy(start)
    history = np.zeros((HISTORY, 4))
    for command in commands:
        before = trial.observation
        trial.step(command)
        history = advance(history, command, trial.observation - before)
    return trial, history


def endpoint(trial, command):
    branch = deepcopy(trial)
    branch.step(command)
    branch.step(command)
    return branch.observation


def collect(seed, count=PROBES, *, matched=False):
    """Simulate both signs from the same state, preserving the delayed command queue."""
    opening, probes = draws(seed, count, matched=matched)
    starts = {name: Trial(name, seed) for name in ARMS}
    histories = {name: np.empty((count, HISTORY, 4)) for name in ARMS}
    effects = {name: np.empty_like(probes) for name in ARMS}
    for i, (commands, probe) in enumerate(zip(opening, probes, strict=True)):
        readings = []
        for name, start in starts.items():
            trial, histories[name][i] = replay(start, commands)
            readings.append(trial.observation)
            effects[name][i] = endpoint(trial, probe) - endpoint(trial, -probe)
        if matched and not np.allclose(*readings, rtol=0, atol=1e-12):
            raise RuntimeError("The matched openings ended at different positions")
    return histories, probes, effects


def score(model, histories, probes, effects):
    """Pool squared errors within each trial. The predictor receives no simulator metadata."""
    held = np.repeat(probes[:, None], 2, axis=1)
    rows, full = {}, {}
    for name in ARMS:
        row = {"none": rmse(effects[name])}
        for length in LENGTHS:
            past = histories[name].copy()
            past[:, : HISTORY - length] = 0
            predicted = (model.rollout(past, held) - model.rollout(past, -held)).sum(axis=1)
            row[str(length)] = rmse(predicted - effects[name])
            if length == HISTORY:
                full[name] = predicted
        rows[name] = row
    # Commands are paired exactly. The other full prediction is the swapped-history prediction.
    ordinary, delayed = ARMS
    rows[ordinary]["swapped"] = rmse(full[delayed] - effects[ordinary])
    rows[delayed]["swapped"] = rmse(full[ordinary] - effects[delayed])
    gap = effects[ordinary] - effects[delayed]
    rows["gap"] = {"none": rmse(gap), "8": rmse(full[ordinary] - full[delayed] - gap)}
    return rows


def measure(init, *, episodes=EPISODES, epochs=EPOCHS, trials=TRIALS, probes=PROBES):
    models = fit(init, episodes=episodes, epochs=epochs)
    cases = {
        case: {
            "parameters": sum(w.size for w in model.weights),
            "updates": steps,
            "physical": episodes * STEPS,
            "trials": [],
        }
        for case, (model, steps) in models.items()
    }
    first = 28000 + (init - INITS.start) * TRIALS
    for seed in range(first, first + trials):
        primary = collect(seed, probes)
        matched = collect(seed, probes, matched=True)
        for case, (model, _) in models.items():
            row = {"seed": seed, **score(model, *primary), "matched": score(model, *matched)}
            cases[case]["trials"].append(row)
    return {"init": init, "cases": cases}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        [(i,) for i in INITS],
        measure,
        episodes=EPISODES,
        steps=STEPS,
        epochs=EPOCHS,
        batch=BATCH,
        cases=CASES,
        training_delays_ticks=TRAIN_DELAYS,
        test_delay_ticks=TICKS,
        histories=LENGTHS,
        probes_per_panel=PROBES,
        trials_per_init=TRIALS,
    )
