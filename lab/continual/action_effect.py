"""Fit the same world model to paired outcomes with and without a penalty on action effects."""

from copy import deepcopy
from itertools import product

import numpy as np

from ..transfer.evaluate import DECISIONS, rmse
from ..transfer.heldout import SCENARIOS, Trial
from ..transfer.model import SCALE
from . import scale
from .branches import collect, stack
from .core import train, transitions
from .data import LENGTH
from .ports import PortPredictor
from .run import arguments, run
from .worlds import FAMILIES

INITS = range(130, 136)
CASES = ("paired", "effect")
EPISODES = 1024
EPOCHS = 8
PAIRS = 64
WIDTH = 48
HISTORY = 8


def paired_data(start, commands):
    """Keep one causal history per pair and both measured changes, in (+a, -a) order."""
    body = deepcopy(start)
    readings = [body.observation]
    opposite = []
    for action in commands:
        other = deepcopy(body)
        other.step(-action)
        opposite.append(other.observation - body.observation)
        body.step(action)
        readings.append(body.observation)
    past, actions, change = transitions(np.stack(readings, axis=1), commands.swapaxes(0, 1), HISTORY)
    negative = np.stack(opposite, axis=1).reshape(change.shape)
    return past, actions, np.stack((change, negative), axis=1)


class PairedLoss:
    """Adapt paired labels to the ordinary trainer. Only the predictor has weights."""

    def __init__(self, model, case):
        if case not in CASES:
            raise ValueError(f"Unknown paired objective {case!r}")
        self.model = model
        self.weights = model.weights
        self.case = case

    def loss_and_gradients(self, past, actions, changes):
        past, actions = self.model._inputs(past, actions)
        count, motors = actions.shape
        sensors = past.shape[-1] - motors
        if len(past) != count or changes.shape != (count, 2, sensors):
            raise ValueError("Expected one history and both sensor outcomes per command")
        histories = np.repeat(past, 2, axis=0)
        commands = np.stack((actions, -actions), axis=1).reshape(-1, motors)
        targets = changes.reshape(-1, sensors)
        if self.case == "paired":
            return self.model.loss_and_gradients(histories, commands, targets)

        predicted, cache = self.model._forward(histories, commands)
        error = predicted - targets / SCALE
        norm = np.hypot(1, error)
        half = (error[::2] - error[1::2]) / 2
        effect_norm = np.hypot(1, half)
        loss = (np.mean(norm - 1) + np.mean(effect_norm - 1)) / 2

        # Half as many differences as predictions cancels the 1/2 in the
        # derivative of the half-difference. Each pair gets opposite signs.
        grad = error / norm
        effect_grad = half / effect_norm
        grad[::2] += effect_grad
        grad[1::2] -= effect_grad
        return float(loss), self.model._backward(cache, grad / (2 * error.size))


def fit(seed, *, episodes=EPISODES, epochs=EPOCHS):
    if episodes < len(FAMILIES) or episodes % len(FAMILIES):
        raise ValueError("Use a positive balanced mixture across training families")
    blocks = []
    for family in FAMILIES:
        start, commands, _ = collect(seed, family, episodes // len(FAMILIES), 0)
        blocks.append(paired_data(start, commands))
    data = stack(blocks)
    models = {}
    for case in CASES:
        model = PortPredictor(seed, history=HISTORY, width=WIDTH)
        steps = train(PairedLoss(model, case), [data], seed, epochs=epochs, batch=PAIRS)
        models[case] = model, steps
    return models


def held_effects(trial, commands):
    """Fork twice from each replay prefix. The replay itself advances just once."""
    readings = [trial.observation]
    effects = []
    for command in commands:
        negative = deepcopy(trial)
        trial.step(command)
        readings.append(trial.observation)
        positive = deepcopy(trial)
        positive.step(command)
        negative.step(-command)
        negative.step(-command)
        effects.append(positive.observation - negative.observation)
    past, _, _ = transitions(np.array(readings)[None], commands[None], HISTORY)
    return past, np.array(effects)


def two_step_error(model, past, commands, effects):
    """Repeat each sign on its own predicted second history as in the two-step planner."""
    held = np.repeat(commands[:, None], 2, axis=1)
    predicted = (model.rollout(past, held) - model.rollout(past, -held)).sum(axis=1)
    return rmse(predicted - effects)


def measure(init):
    models = fit(init)
    first = 20000 + (init - INITS.start) * 4
    records = {
        case: {
            "parameters": sum(w.size for w in model.weights),
            "updates": steps,
            "physical": 2 * EPISODES * LENGTH,
            "source": scale.source_panel(model, init),
            "trials": [],
        }
        for case, (model, steps) in models.items()
    }
    for name, seed in product(SCENARIOS, range(first, first + 4)):
        # The same public random playback as scale.test, separate from control.
        commands = np.random.default_rng([seed, 4]).uniform(-1, 1, (DECISIONS, 2))
        past, effects = held_effects(Trial(name, seed), commands)
        for case, (model, _) in models.items():
            trial = scale.test(model, name, seed)
            trial["effect_rmse_2"] = two_step_error(model, past, commands, effects)
            trial["no_effect_2"] = rmse(effects)
            records[case]["trials"].append(trial)
    return {"init": init, "cases": records}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args, [(i,) for i in INITS], measure,
        episodes=EPISODES, epochs=EPOCHS, pairs_per_batch=PAIRS, families=FAMILIES, cases=CASES,
    )
