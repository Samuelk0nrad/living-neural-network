"""Test whether varied scalar rewards improve short-context inference on a held-out ring."""

from itertools import product

import numpy as np

from . import balanced, ring
from .core import advance, train
from .data import SHAPES, datasets
from .goals import _score, shifted_examples
from .lifetime import STEPS, GeneratedBody, schedule
from .run import arguments, run
from .worlds import FAMILIES

INITS = range(270, 276)
LIVES = 4
CASES = ("baseline", "diverse")


def smooth_rewards(readings, rng, features=12):
    """One bounded, generic random Fourier reward per episode."""
    batch = len(readings)
    dimensions = min(2, readings.shape[-1])
    frequencies = rng.normal(0, 2.0, (batch, 1, features, dimensions))
    phases = rng.uniform(-np.pi, np.pi, (batch, 1, features))
    x = readings[:, :, None, :dimensions]
    raw = np.cos(np.sum(x * frequencies, axis=-1) + phases).mean(axis=-1)
    return np.tanh(raw * 2.0)


def reward_examples(prepare, seed):
    """Match centered/random goal labels, replacing half with hidden smooth rewards."""

    def relabel(observations, actions, labels, history):
        episodes, _, sensors = observations.shape
        rng = np.random.default_rng([seed, 755, sensors, actions.shape[-1]])
        varied = rng.permutation(episodes)[: episodes // 2]
        labels[varied] = smooth_rewards(observations[varied, 1:], rng)
        return prepare(observations, actions, labels, history)

    return shifted_examples(relabel, seed)


def fit(init, case, *, episodes=balanced.EPISODES, epochs=balanced.PASSES):
    if case == "baseline":
        return balanced.fit(init, "motion", True, episodes=episodes, epochs=epochs)
    if case != "diverse":
        raise ValueError(f"Unknown case {case!r}")
    model = balanced.BalancedProbe(init, "motion", True)
    data = datasets(init, episodes, shapes=SHAPES, prepare=reward_examples(balanced.examples, init))
    updates = train(model, data, init, epochs=epochs)
    return model, updates


def prediction_metrics(model, family, seed):
    """Use only the last eight observed outcomes to score a new measured reading."""
    body = GeneratedBody(family, seed, sensors=5, motors=3)
    draws = schedule(seed, 91, 3, STEPS, grid=False)
    x = []
    histories = []
    past = np.zeros((model.history, body.motors + len(body.observation)))
    for _, action, _ in draws:
        before = body.observation.copy()
        histories.append(past.copy())
        body.step(action)
        after = body.observation.copy()
        x.append(after)
        past = advance(past, action, after - before)
    x = np.asarray(x)
    histories = np.asarray(histories)
    actual_targets = {"center": _score(x, 0.0), "ring": ring.ring_reward(x)}
    result = {"queries": STEPS - model.history}
    for objective, targets in actual_targets.items():
        warm_sq, cold_sq = [], []
        for t in range(model.history, STEPS):
            memory = np.zeros((model.history, x.shape[1] + 2))
            memory[:, :-2] = x[t - model.history : t]
            memory[:, -2] = targets[t - model.history : t]
            memory[:, -1] = 1
            past = histories[t]
            warm = model.score(x[t : t + 1], model.adjust(memory, past))
            cold_memory = memory.copy()
            cold_memory[:, -2:] = 0
            cold = model.score(x[t : t + 1], model.adjust(cold_memory, past))
            warm_sq.append(float((warm[0] - targets[t]) ** 2))
            cold_sq.append(float((cold[0] - targets[t]) ** 2))
        result[objective] = {
            "warm_rmse": float(np.sqrt(np.mean(warm_sq))),
            "cold_rmse": float(np.sqrt(np.mean(cold_sq))),
        }
    return result


def evaluate(model, init, case, updates):
    first = 34000 + (init - INITS.start) * LIVES
    instances = list(product(FAMILIES, range(first, first + LIVES)))
    trials = []
    for family, seed in instances:
        row = ring.pair(model, "frozen", family, seed)
        row["prediction"] = prediction_metrics(model, family, seed + 1000)
        trials.append(row)
    result = {
        "init": init,
        "case": case,
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "trials": trials,
    }
    if case == "baseline":
        result["controls"] = [ring.controls(family, seed) for family, seed in instances]
    return result


def measure(init, case):
    model, updates = fit(init, case)
    return evaluate(model, init, case, updates)


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        list(product(INITS, CASES)),
        measure,
        families=FAMILIES,
        cases=CASES,
        episodes=balanced.EPISODES,
        epochs=balanced.PASSES,
        shapes=SHAPES,
        lives=LIVES,
        steps=STEPS,
        feedback=ring.FEEDBACK,
    )
