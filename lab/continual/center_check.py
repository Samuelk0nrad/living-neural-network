"""Replicate centered motion weighting and independently reassign the rewarded readings."""

from copy import deepcopy
from itertools import product

import numpy as np

from . import balanced, units
from .data import SHAPES
from .generalize import PUBLIC, make_body
from .goals import _score
from .lifetime import STEPS
from .run import arguments, run
from .worlds import FAMILIES

INITS = range(200, 206)
LIVES = 8
TESTS = (*units.TESTS, "reassigned")
PAIR_STREAM = 754


class ReassignedBody(units.UnitBody):
    """Keep the original visible interface, physics and target. Change only scoring."""

    def __init__(self, family, seed):
        super().__init__(family, seed, "original")
        rng = np.random.default_rng([seed, PAIR_STREAM])
        self.reward_pair = np.sort(rng.choice(self.sensors, size=2, replace=False))

    def step(self, action):
        # All three motors are active. Advance the same physical body once,
        # taking the reward coordinates before the observer's wire permutation.
        scored = self.body
        scored.body.step(np.asarray(action))
        target = -scored.target if len(scored.scores) >= STEPS // 2 else scored.target
        reward = float(_score(scored.observation[self.reward_pair], target))
        scored.scores.append(reward)
        return reward


def trial(model, name, seed, test):
    row = {"body": name, "seed": seed, "test": test}
    if test == "reassigned":
        body = ReassignedBody(name, seed)
        row["reward_pair"] = body.reward_pair.tolist()
    else:
        body = units.UnitBody(name, seed, test)
    return {**row, **balanced.visit(model, body, seed)}


def evaluate(model, init, updates, first):
    trials = [
        trial(model, name, seed, test) for name, seed, test in product(FAMILIES, range(first, first + LIVES), TESTS)
    ]
    native = []
    for name, seed in product(PUBLIC, range(first + 100, first + 100 + LIVES)):
        body = make_body(name, seed)
        neutral = units.visit(None, deepcopy(body), seed)
        native.append({"body": name, "seed": seed, "neutral": neutral, **balanced.visit(model, body, seed)})
    return {
        "init": init,
        "mode": model.mode,
        "centered": model.centered,
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "trials": trials,
        "native": native,
    }


def measure(init, centered):
    model, updates = balanced.fit(init, "motion", centered)
    first = 27000 + (init - INITS.start) * LIVES
    return evaluate(model, init, updates, first)


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        list(product(INITS, (False, True))),
        measure,
        families=FAMILIES,
        tests=TESTS,
        public=PUBLIC,
        episodes=balanced.EPISODES,
        epochs=balanced.PASSES,
        shapes=SHAPES,
        pair_stream=PAIR_STREAM,
    )
