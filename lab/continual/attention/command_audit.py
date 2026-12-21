"""Compare frozen two-step forecasts with every command's measured effects on copied states."""

from collections import defaultdict
from copy import copy, deepcopy
from itertools import islice, product

import numpy as np

from ...transfer.model import SCALE
from .. import command_interval, proposal_sampling
from ..context import ContextAgent
from ..data import SHAPES
from ..goals import _score
from ..worlds import FAMILIES, Batch

WORLDS = 8
PREFIXES = (32, 128)
HISTORIES = ("uniform", "held4")
GOALS = ("reached", "independent")
COORDINATES = ("original", "centered")
DELAYS = (0, 40)
GROUPS = ("prefix", "history", "delay_ms", "goal", "coordinates")


def _menus(seed, layout, slot, prefix):
    """Use a balanced sample of the live 19- and 21-command menu distributions."""
    rng = np.random.default_rng([seed, 7061, layout, slot, prefix])
    bank = command_interval.proposals(int(rng.integers(2**31)), SHAPES[layout][1], 4, "budget")
    return [proposal_sampling.transform(menu, "radius-square") for menu in islice(bank, WORLDS)]


def _branches(body, menus):
    """Clone every pending drive and velocity before issuing any new command."""
    width = max(map(len, menus))
    proposals = np.zeros((body.count, width, body.motors))
    for row, menu in enumerate(menus):
        proposals[row, : len(menu)] = menu
    outcomes = np.empty((body.count, width, 2, body.sensors))
    for j in range(width):
        branch = deepcopy(body)
        for step in range(2):
            branch.step(proposals[:, j])
            outcomes[:, j, step] = branch.observation
    # The two extra zero commands used for batching the smaller menus
    # are removed before any model sees them or any metric is computed.
    return [y[: len(menu)] for y, menu in zip(outcomes, menus, strict=True)]


def states(seed, layout, slot, history, delay_ms):
    """Matched generated histories, proposed commands and raw endpoint measurements."""
    if history not in HISTORIES or delay_ms not in DELAYS:
        raise ValueError("Unknown command history or delay")
    sensors, motors = SHAPES[layout]
    rng = np.random.default_rng([seed, 7062, layout, slot])
    world = Batch(
        rng,
        WORLDS,
        family=FAMILIES[slot],
        sensors=sensors,
        motors=motors,
        ticks=4,
        delay_ticks=np.full(WORLDS, delay_ms // 20),
    )
    commands = rng.uniform(-1, 1, (max(PREFIXES), WORLDS, motors))
    if history == "held4":
        commands = commands[::4].repeat(4, axis=0)
    anchors = rng.integers(1, min(PREFIXES), WORLDS)
    independent = rng.uniform(-0.55, 0.55, (WORLDS, min(2, sensors)))
    order = rng.random((WORLDS, sensors)).argsort(axis=1)
    readings = [world.observation]
    for t, action in enumerate(commands, 1):
        world.step(action)
        readings.append(world.observation)
        if t in PREFIXES:
            menus = _menus(seed, layout, slot, t)
            outcomes = _branches(world, menus)
            path = np.stack(readings, axis=1)
            for i, menu in enumerate(menus):
                goals = {"reached": path[i, anchors[i], :2], "independent": independent[i]}
                yield path[i], commands[:t, i], menu, outcomes[i], goals, order[i]


class _Capture:
    """Record the two motion forecasts from the actual ContextAgent calls."""

    def __init__(self, base):
        self.base = base
        self.changes = []

    def __getattr__(self, name):
        return getattr(self.base, name)

    def predict(self, past, candidates, **kwargs):
        delta = self.base.predict(past, candidates, **kwargs)
        self.changes.append(delta)
        return delta


def predict(net, readings, actions, rewards, menu):
    """Score only the completed transitions, current readings and menu."""
    agent = ContextAgent(copy(net), "frozen", 0)
    trace = _Capture(net.dynamics)
    agent.model.dynamics = trace
    motors = actions.shape[1]
    agent.connect(readings.shape[1] + 1, motors)
    # Restore the same rows as calling observe() for each completed command.
    # Retain its exact after = before + change arithmetic for reward fitting.
    seen = np.column_stack((readings, np.r_[0.0, rewards]))
    changes = np.diff(seen, axis=0)
    n = min(len(actions), len(agent.past))
    agent.past[-n:, :motors] = actions[-n:]
    agent.past[-n:, motors:] = (changes[-n:, :-1] / SCALE).clip(-4, 4)
    k = min(len(actions), len(agent.memory))
    agent.memory[-k:, :-1] = (seen[:-1] + changes)[-k:]
    agent.memory[-k:, -1] = 1
    scores = agent.forecasts(seen[-1], menu, horizon=2)
    motion = np.stack(trace.changes, axis=1).cumsum(axis=1)
    return motion, scores


def metrics(motion, scores, actual, rewards):
    """One equally weighted menu. Column zero of the menu is always the zero command."""
    if (
        motion.shape != actual.shape
        or motion.ndim != 3
        or motion.shape[:2] != scores.shape
        or rewards.shape != scores.shape
        or len(scores) < 3
        or scores.shape[1] != 2
        or not all(np.isfinite(v).all() for v in (motion, scores, actual, rewards))
    ):
        raise ValueError("Expected finite, matching two-step forecasts and outcomes")
    predicted, measured = scores.mean(axis=1), rewards.mean(axis=1)
    chosen = int(np.argmax(predicted))
    regret = measured.max() - measured

    def effect(x):
        return x[1:] - x[0]

    # A tied prediction gets half credit and incurs half the available cost.
    # True ties cannot incur cost. They also count as half in the rank metric.
    a, b = np.triu_indices(len(measured), 1)
    gap = measured[a] - measured[b]
    agreement = (1 + np.sign(gap) * np.sign(predicted[a] - predicted[b])) / 2
    cost = abs(gap) * (1 - agreement)
    zero = a == 0
    return {
        "motion_mse": np.mean((effect(motion) - effect(actual)) ** 2),
        "motion_null_mse": np.mean(effect(actual) ** 2),
        "reward_mse": np.mean((effect(predicted) - effect(measured)) ** 2),
        "reward_null_mse": np.mean(effect(measured) ** 2),
        "rank": agreement.mean(),
        "rank_nonzero": agreement[~zero].mean(),
        "rank_zero": agreement[zero].mean(),
        "pair_regret": cost[~zero].mean(),
        "pair_zero_regret": cost[zero].mean(),
        "menu_regret": regret[chosen],
        "random_regret": regret.mean(),
        "zero_regret": regret[0],
        "best_rate": float(regret[chosen] == 0),
        "zero_rate": float(chosen == 0),
    }


def _summary(rows):
    result = {"menus": len(rows)}
    for key in rows[0]:
        value = np.mean([r[key] for r in rows])
        if key.endswith("_mse"):
            result[key.removesuffix("_mse") + "_rmse"] = float(np.sqrt(value))
        else:
            result[key] = float(value)
    return result


def measure(net, seed):
    """Return JSON-native results for one configured frozen network and one world seed."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    cells = defaultdict(list)
    for layout, slot, history, delay in product(range(len(SHAPES)), range(len(FAMILIES)), HISTORIES, DELAYS):
        for path, actions, menu, outcomes, goals, order in states(int(seed), layout, slot, history, delay):
            measured = (outcomes - path[-1])[..., order]
            for goal, target in goals.items():
                rewards = _score(path[1:], target)
                labels = _score(outcomes, target)
                for coordinates in COORDINATES:
                    inputs = path.copy()
                    if coordinates == "centered":
                        inputs[:, :2] -= target
                    motion, scores = predict(net, inputs[:, order], actions, rewards, menu)
                    key = len(actions), history, delay, goal, coordinates
                    cells[key].append(metrics(motion, scores, measured, labels))
    return {
        "seed": int(seed),
        "summary": _summary([row for group in cells.values() for row in group]),
        "cells": [{**dict(zip(GROUPS, key, strict=True)), **_summary(rows)} for key, rows in cells.items()],
    }
