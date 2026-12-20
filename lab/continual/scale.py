"""Vary experience, training steps, model width and diversity separately."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from ..transfer.evaluate import exploration, probe, rmse
from ..transfer.heldout import SCENARIOS
from ..transfer.model import GRID
from .core import Agent, prediction_error, train, transitions
from .data import LENGTH, datasets
from .lifetime import visit_body
from .ports import PortPredictor
from .run import arguments, run
from .worlds import FAMILIES, generate


@dataclass(frozen=True)
class Case:
    width: int = 48
    episodes: int = 4096
    epochs: int = 8
    rich: bool = True
    varied: bool = True


CASES = {
    "anchor": Case(),
    "small": Case(width=16),
    "large": Case(width=128),
    "fixed": Case(varied=False),
    "narrow": Case(rich=False),
    "narrow_fixed": Case(rich=False, varied=False),
}
for budget in (256, 1024, 16384):
    CASES[f"steps_{budget}"] = Case(episodes=budget, epochs=32768 // budget)
    CASES[f"passes_{budget}"] = Case(episodes=budget)


def source_panel(model, seed):
    scores = {}
    for i, family in enumerate(FAMILIES):
        obs, actions, _ = generate(np.random.default_rng([seed, 31, i]), 64, LENGTH, family=family)
        data = transitions(obs, actions, model.history)
        scores[family] = {"rmse": prediction_error(model, data), "persistence": rmse(data[2])}
    return scores


def test(model, name, seed):
    from ..transfer.heldout import Trial

    replay = np.random.default_rng([seed, 4]).uniform(-1, 1, (200, 2))
    changes, effect = probe(name, seed, replay)
    path = np.vstack((np.zeros((1, 2)), changes.cumsum(axis=0)))
    past, actions, _ = transitions(path[None], replay[None], model.history)
    change = model.predict(past, actions)
    opposite = model.predict(past, -actions)
    commands, explore = exploration(seed)
    agent = Agent(model, "frozen", seed)
    choices = [(random, action, GRID) for random, action in zip(explore, commands, strict=True)]
    row, _ = visit_body(agent, Trial(name, seed), choices, horizon=2, reward=False, last_reward=0)
    return {
        "seed": seed,
        "body": name,
        "rmse": rmse(change - changes),
        "persistence": rmse(changes),
        "effect_rmse": rmse(change - opposite - effect),
        "no_effect": rmse(effect),
        **row,
    }


def fit(key, seed):
    case = CASES[key]
    model = PortPredictor(seed, width=case.width)
    data = datasets(seed, case.episodes, rich=case.rich, varied=case.varied, pool=16384)
    steps = train(model, data, seed, epochs=case.epochs)
    return model, steps


def measure(key, seed):
    case = CASES[key]
    model, steps = fit(key, seed)
    first = 5000 + seed * 4
    return {
        "condition": key,
        "init": seed,
        "parameters": sum(w.size for w in model.weights),
        "updates": steps,
        "unique": case.episodes * LENGTH,
        "source": source_panel(model, seed),
        "trials": [test(model, name, s) for name, s in product(SCENARIOS, range(first, first + 4))],
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    args = parser.parse_args()
    jobs = list(product(args.cases, range(3)))
    run(args, jobs, measure, settings={k: asdict(CASES[k]) for k in args.cases})
