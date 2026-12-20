"""Fit the same predictor on recorded commands with one-step or four-step losses."""

from copy import deepcopy
from itertools import product

import numpy as np

from ..transfer.evaluate import DECISIONS, rmse
from ..transfer.heldout import SCENARIOS, Trial
from ..transfer.model import GRID, SCALE
from .core import Agent, advance, train, transitions
from .data import LENGTH, datasets
from .ports import PortPredictor
from .run import arguments, run
from .scale import source_panel, test
from .worlds import FAMILIES, generate

INITS = range(120, 126)
CASES = ("teacher", "delta", "path")
EPISODES, EPOCHS, BATCH = 1024, 16, 32
HISTORY, WIDTH, DEPTH = 8, 48, 4
HORIZONS = (1, 2, 4, 8)
GRID_TIMES = range(HISTORY, DECISIONS - 1, 24)
LIVES = 4


def blocks(observations, actions, steps, *, start=0, history=HISTORY):
    """Keep only the pre-block history. Each block ends within a single episode."""
    episodes, length, motors = actions.shape
    if steps < 1 or not 0 <= start < length or (length - start) % steps:
        raise ValueError("Expected complete blocks after the prefix in every episode")
    past, _, changes = transitions(observations, actions, history)
    sensors = changes.shape[-1]
    return (
        past.reshape(episodes, length, history, -1)[:, start::steps].reshape(-1, history, motors + sensors),
        actions[:, start:].reshape(-1, steps, motors),
        changes.reshape(episodes, length, sensors)[:, start:].reshape(-1, steps, sensors),
    )


class BlockLoss:
    """Expose a training objective to core.train without changing the model or optimizer."""

    def __init__(self, model, case):
        if case not in CASES:
            raise ValueError(f"Unknown loss {case!r}")
        self.model, self.weights, self.case = model, model.weights, case

    def loss_and_gradients(self, past, actions, delta):
        batch, steps, motors = actions.shape
        if steps < 1 or past.ndim != 3 or len(past) != batch:
            raise ValueError("Need one history per action sequence and at least one step")
        past, _ = self.model._inputs(past, actions[:, 0])
        sensors = past.shape[2] - motors
        if delta.shape != (batch, steps, sensors):
            raise ValueError("Expected one measured change per step and sensor")
        if self.case == "teacher":
            # Reconstruct the ordinary causal examples in the same minibatch order.
            rows = [past]
            for t in range(steps - 1):
                rows.append(advance(rows[-1], actions[:, t], delta[:, t]))
            return self.model.loss_and_gradients(
                np.stack(rows, axis=1).reshape(-1, *past.shape[1:]),
                actions.reshape(-1, motors),
                delta.reshape(-1, sensors),
            )

        # Forward predictions use no measurements after the beginning of a block.
        predicted = np.empty(delta.shape)
        caches = []
        for t in range(steps):
            predicted[:, t], cache = self.model._forward(past, actions[:, t])
            caches.append(cache)
            if t + 1 < steps:
                past = advance(past, actions[:, t], SCALE * predicted[:, t])

        error = predicted - delta / SCALE
        if self.case == "path":
            error = error.cumsum(axis=1)
        norm = np.hypot(1, error)
        grad = error / (norm * error.size)
        if self.case == "path":
            # Each displacement contributes to every subsequent endpoint.
            grad = grad[:, ::-1].cumsum(axis=1)[:, ::-1]

        total = [np.zeros_like(w) for w in self.weights]
        for t in reversed(range(steps)):
            weights, history = self.model._backward(caches[t], grad[:, t], with_history=True)
            for accumulated, update in zip(total, weights, strict=True):
                accumulated += update
            # Only the last n history rows were predicted inside this block.
            # Route their gradients straight to those outputs through the clip.
            n = min(t, self.model.history)
            if n:
                feedback = slice(t - n, t)
                grad[:, feedback] += history[:, -n:, motors:] * (np.abs(predicted[:, feedback]) < 4)
        return float(np.mean(norm - 1)), total


def fit(seed, *, episodes=EPISODES, epochs=EPOCHS):
    def prepare(observations, commands, rewards, history):
        return blocks(observations, commands, DEPTH, history=history)

    data = datasets(seed, episodes, history=HISTORY, prepare=prepare)
    models = {}
    for case in CASES:
        model = PortPredictor(seed, history=HISTORY, width=WIDTH)
        updates = train(BlockLoss(model, case), data, seed, epochs=epochs, batch=BATCH)
        models[case] = model, updates
    return models


def drift(model, data):
    """RMSE of the endpoint displacement under the actual recorded action sequence."""
    past, commands, changes = data
    predicted = model.rollout(past, commands).cumsum(axis=1)
    measured = changes.cumsum(axis=1)
    return {
        str(k): {"error": rmse(predicted[:, k - 1] - measured[:, k - 1]), "still": rmse(measured[:, k - 1])}
        for k in HORIZONS
    }


def source_blocks(seed, count=64):
    """Same independent stream as scale.source_panel, after eight measured commands."""
    return {
        family: blocks(
            *generate(np.random.default_rng([seed, 31, i]), count, LENGTH, family=family)[:2],
            HORIZONS[-1],
            start=HISTORY,
        )
        for i, family in enumerate(FAMILIES)
    }


def replay(name, seed):
    """Fork before each probe. Only the original random commands advance the recording."""
    trial = Trial(name, seed)
    commands = np.random.default_rng([seed, 4]).uniform(-1, 1, (DECISIONS, 2))
    readings = [trial.observation]
    costs = []
    for t, command in enumerate(commands):
        if t in GRID_TIMES:
            distances = []
            for candidate in GRID:
                branch = deepcopy(trial)
                branch.step(candidate)
                branch.step(candidate)
                distances.append(np.sum(branch.observation**2))
            costs.append(distances)
        trial.step(command)
        readings.append(trial.observation)
    observations = np.stack(readings)
    data = blocks(observations[None], commands[None], HORIZONS[-1], start=HISTORY)
    indices = (np.array(GRID_TIMES) - HISTORY) // HORIZONS[-1]
    return data, (data[0][indices], observations[GRID_TIMES], np.array(costs))


def regret(model, probe):
    """Excess squared goal distance of the planner's choice over the measured grid minimum."""
    past, observations, costs = probe
    planner = Agent(model, "frozen", 0)
    selected = []
    for prefix, before in zip(past, observations, strict=True):
        planner.past = prefix
        choice = planner.choose(before, GRID, horizon=2)
        selected.append(np.flatnonzero(np.all(GRID == choice, axis=1)).item())
    return float(np.mean(costs[np.arange(len(costs)), selected] - costs.min(axis=1)))


def measure(init, *, episodes=EPISODES, epochs=EPOCHS, lives=LIVES):
    models = fit(init, episodes=episodes, epochs=epochs)
    first = 19000 + (init - INITS.start) * LIVES
    return evaluate(init, models, first, episodes=episodes, lives=lives)


def evaluate(init, models, first, *, episodes=EPISODES, lives=LIVES):
    """Use identical simulated starts and private grids for each model in a matched study."""
    source = source_blocks(init)
    cases = {}
    for case, (model, steps) in models.items():
        cases[case] = {
            "parameters": sum(w.size for w in model.weights),
            "updates": steps,
            "physical": episodes * LENGTH,
            "source": source_panel(model, init),
            "drift": {family: drift(model, data) for family, data in source.items()},
            "trials": [],
        }
    for name, seed in product(SCENARIOS, range(first, first + lives)):
        data, probe = replay(name, seed)
        for case, (model, _) in models.items():
            trial = test(model, name, seed)
            trial.update(drift=drift(model, data), regret=regret(model, probe))
            cases[case]["trials"].append(trial)
    return {"init": init, "cases": cases}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        [(i,) for i in INITS],
        measure,
        episodes=EPISODES,
        epochs=EPOCHS,
        batch_blocks=BATCH,
        depth=DEPTH,
        horizons=HORIZONS,
        grid_times=list(GRID_TIMES),
        families=FAMILIES,
        cases=CASES,
    )
