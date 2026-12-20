"""Confirm the prespecified data, width and diversity comparisons on a new family."""

from dataclasses import asdict
from itertools import product

from ..transfer.evaluate import exploration
from ..transfer.model import GRID
from .core import Agent
from .data import LENGTH
from .lifetime import GeneratedBody, visit_body
from .run import arguments, run
from .scale import CASES, fit, source_panel
from .worlds import HOLDOUT

CHOICES = ("anchor", "large", "narrow", "steps_16384")


def trial(model, seed):
    commands, explore = exploration(seed)
    draws = [(random, action, GRID) for random, action in zip(explore, commands, strict=True)]
    policy = Agent(model, "frozen", seed)
    scores, _ = visit_body(policy, GeneratedBody(HOLDOUT, seed), draws, horizon=2, reward=False, last_reward=0)
    return {"body": HOLDOUT, "seed": seed, **scores}


def measure(key, seed):
    model, steps = fit(key, seed)
    first = 9200 + (seed - 20) * 8
    return {
        "condition": key,
        "init": seed,
        "parameters": sum(w.size for w in model.weights),
        "updates": steps,
        "unique": CASES[key].episodes * LENGTH,
        "source": source_panel(model, seed),
        "trials": [trial(model, s) for s in range(first, first + 8)],
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    jobs = list(product(CHOICES, range(20, 26)))
    run(args, jobs, measure, settings={k: asdict(CASES[k]) for k in CHOICES})
