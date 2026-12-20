"""Independent, matched tests of prediction, action selection and retention."""

from copy import deepcopy

import numpy as np

from ..worlds.base import DT
from . import TICKS
from .generate import generate
from .heldout import SCENARIOS, Trial
from .model import HISTORY, Learner, Predictor, examples
from .train import STEPS, pretrain

DECISIONS = 200
BLOCK = 20
EARLY = 50


def rmse(error):
    return float(np.sqrt(np.mean(np.square(error))))


def probe(name, seed, commands):
    """Fork before each action. Only the original trajectory can be learned from."""
    trial = Trial(name, seed)
    delta, effect = [], []
    for command in commands:
        other = deepcopy(trial)
        before = trial.observation
        trial.step(command)
        other.step(-command)
        delta.append(trial.observation - before)
        effect.append(trial.observation - other.observation)
    return np.array(delta), np.array(effect)


def predict(agent, commands, delta, effect):
    errors, responses = [], []
    for command, change in zip(commands, delta, strict=True):
        actual, opposite = agent.model.predict(agent.past, np.stack((command, -command)))
        errors.append(actual - change)
        responses.append(actual - opposite)
        agent.observe(command, change)
    residual = np.array(responses) - effect
    first = None
    for end in range(BLOCK, len(commands) + 1, BLOCK):
        window = slice(end - BLOCK, end)
        if rmse(residual[window]) < rmse(effect[window]):
            first = end * TICKS * DT
            break
    return {
        "prediction_rmse": rmse(errors),
        "effect_rmse": rmse(residual),
        "first_block_end_s": first,
    }


def control(name, seed, commands, explore, agent=None):
    trial = Trial(name, seed)
    rewards = []
    for command, random in zip(commands, explore, strict=True):
        before = trial.observation
        if agent is not None and not random:
            command = agent.choose(before)
        rewards.append(trial.step(command))
        if agent is not None:
            agent.observe(command, trial.observation - before)
    return {
        "early_reward": float(np.mean(rewards[:EARLY])),
        "reward": float(np.mean(rewards)),
        "late_reward": float(np.mean(rewards[len(rewards) // 2 :])),
        "crashes": trial.crashes,
    }


def retention(model, source):
    past, actions, delta = source
    return rmse(model.predict(past, actions) - delta)


def exploration(seed):
    rng = np.random.default_rng([seed, 5])
    commands = rng.uniform(-1, 1, (DECISIONS, 2))
    explore = rng.random(DECISIONS) < 0.15
    explore[:HISTORY] = True
    return commands, explore


def evaluate(name, seed, conditions, source):
    # Different random streams for the replay and the closed loop. Neither continuation
    # nor counterfactual data from the prediction test can enter the control trial.
    replay = np.random.default_rng([seed, 4]).uniform(-1, 1, (DECISIONS, 2))
    delta, effect = probe(name, seed, replay)
    commands, explore = exploration(seed)
    results = {
        "neutral": control(name, seed, np.zeros_like(commands), explore),
        "random": control(name, seed, commands, explore),
    }
    for key, (model, frozen) in conditions.items():
        scores = predict(Learner(deepcopy(model), frozen=frozen), replay, delta, effect)
        agent = Learner(deepcopy(model), frozen=frozen)
        scores.update(control(name, seed, commands, explore, agent))
        scores["source_before"] = retention(model, source)
        scores["source_after"] = retention(agent.model, source)
        results[key] = scores
    return {
        "scenario": name,
        "seed": seed,
        "persistence_rmse": rmse(delta),
        "no_effect_rmse": rmse(effect),
        "conditions": results,
    }


def replicate(seed, episodes, trials, weights=None):
    varied = pretrain(seed, episodes)
    fixed = pretrain(seed, episodes, randomized=False)
    if weights is not None:
        varied.save(weights / f"varied-{seed}.npz")
        fixed.save(weights / f"fixed-{seed}.npz")
    conditions = {
        "scratch": (Predictor(seed), False),
        "frozen": (varied, True),
        "online": (varied, False),
        "fixed_frozen": (fixed, True),
        "fixed_online": (fixed, False),
    }
    source = examples(*generate(np.random.default_rng([seed, 3]), 32, STEPS))
    start = 1000 + seed * trials
    return {
        "initialization": seed,
        "trials": [
            evaluate(name, test_seed, conditions, source)
            for name in SCENARIOS
            for test_seed in range(start, start + trials)
        ],
    }
