"""Confirm reward-only control on unfamiliar interfaces and hidden goal reversals."""

from copy import deepcopy
from itertools import product

import numpy as np

from . import condition, value
from .context import ContextAgent
from .core import Agent, train
from .data import SHAPES, datasets
from .generalize import Baseline
from .goals import _ScoredBody
from .lifetime import ROUTE, STEPS, GeneratedBody, lifetime, schedule, visit_body
from .ports import PortPredictor
from .run import arguments, run
from .wired import Wired
from .worlds import HOLDOUT

INITS = range(20, 26)
LIVES = 8
EPISODES = 4096
EPOCHS = 8
REVERSALS = ((2, 2), (5, 3))
# One job per base fit and initialization. Every trial gets a fresh copy.
RECIPES = {
    "motion": ("motion", "motion_frozen"),
    "scratch": ("scratch",),
    "delta": ("delta",),
    "temporary_varied": ("temporary_varied",),
    "passive": ("neutral", "random"),
    "fixed_varied": ("fixed_varied",),
}


def fit(init, recipe):
    if recipe == "passive":
        return None
    if recipe == "scratch":
        return value.ValuePredictor(init, motion=True)
    if recipe in ("temporary_varied", "fixed_varied"):
        return condition.fit(
            init, temporary=recipe == "temporary_varied", varied=True, episodes=EPISODES, epochs=EPOCHS
        )[0]
    if recipe == "motion":
        model = value.ValuePredictor(init, motion=True)
        data = datasets(init, EPISODES, shapes=SHAPES, prepare=value.examples)
    elif recipe == "delta":
        model = PortPredictor(init, width=48)
        data = datasets(init, EPISODES, shapes=SHAPES, reward=True)
    else:
        raise ValueError(f"Unknown training recipe {recipe!r}")
    train(model, data, init, epochs=EPOCHS)
    return model


def agent_for(model, method, seed):
    if method in ("neutral", "random"):
        return Baseline()
    policy = {"temporary_varied": ContextAgent, "delta": Agent}.get(method, value.ValueAgent)
    update = {"motion_frozen": "frozen", "scratch": "online"}.get(method, "slow")
    return policy(deepcopy(model), update, seed)


def switching(model, method, seed):
    bodies = [
        GeneratedBody(HOLDOUT, seed, sensors=5, motors=3),
        Wired("arm", seed + 100_000),
        Wired("cartpole", seed + 200_000),
    ]
    baseline = method if method in ("neutral", "random") else None
    visits = lifetime(
        agent_for(model, method, seed), seed, bodies, horizon=2, grid=False, reward=True, baseline=baseline
    )
    return {"seed": seed, "visits": visits}


def reversal(model, method, seed, sensors, motors):
    body = GeneratedBody(HOLDOUT, seed, sensors=sensors, motors=motors)
    recording = _ScoredBody(body, "reversal", seed)
    draws = schedule(seed, 0, motors, STEPS, grid=False)
    scores, _ = visit_body(agent_for(model, method, seed), recording, draws, horizon=2, reward=True, last_reward=0)
    q = STEPS // 4
    return {
        "seed": seed,
        "sensors": sensors,
        "motors": motors,
        **scores,
        "quarter3": float(np.mean(recording.scores[2 * q : 3 * q])),
        "quarter4": float(np.mean(recording.scores[3 * q :])),
    }


def measure(init, recipe):
    methods = RECIPES[recipe]
    model = fit(init, recipe)
    first = (init - INITS.start) * LIVES
    indices = range(first, first + LIVES)
    runs = []
    for method in methods:
        lives, reversals = [], []
        if method != "fixed_varied":
            lives = [switching(model, method, 9000 + i) for i in indices]
        if method in ("temporary_varied", "fixed_varied"):
            reversals = [reversal(model, method, 9100 + i, *shape) for i, shape in product(indices, REVERSALS)]
        runs.append(
            {
                "init": init,
                "method": method,
                "parameters": sum(w.size for w in model.weights) if model is not None else 0,
                "lives": lives,
                "reversals": reversals,
            }
        )
    return runs


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        list(product(INITS, RECIPES)),
        measure,
        flatten=True,
        episodes=EPISODES,
        epochs=EPOCHS,
        shapes=SHAPES,
        route=ROUTE,
        bodies=(HOLDOUT, "arm", "cartpole"),
        reversal_layouts=REVERSALS,
    )
