"""Cross learned or fixed wire memory with ordinary or switched pretraining episodes."""

from copy import deepcopy
from itertools import product

import numpy as np

from .core import train
from .data import SHAPES, datasets
from .generalize import Baseline
from .lifetime import lifetime
from .mixed import ROUTES, _body, _derangement
from .run import arguments, run
from .value import ValueAgent
from .wire_memory import FixedSequence, WireAgent, WireMemory

INITS = range(70, 76)
EPISODES = 4096
PASSES = 8
METHODS = ("frozen", "slow")


def sequences(seed, switched, *, block=1):
    if block < 1 or 8 % block:
        raise ValueError("Block size must divide the first allowed switch position")

    def prepare(observations, actions, rewards, history):
        n, steps, motors = actions.shape
        delta = np.diff(observations, axis=1)
        targets = np.concatenate((delta, rewards[..., None]), axis=2)
        rows = observations[:, :-1], actions, targets
        if not switched:
            return rows
        if n % 32 or steps < 25:
            raise ValueError("Switch complete groups of 32 episodes with at least 25 decisions")
        rng = np.random.default_rng([seed, 710, observations.shape[-1], motors])
        mixed = tuple(row.copy() for row in rows)
        for start in range(0, n, 32):
            cut = block * int(rng.integers(8 // block, 24 // block + 1))
            source = start + _derangement(rng, 32)
            for column, original in zip(mixed, rows, strict=True):
                column[start : start + 32, cut:] = original[source, cut:]
        return mixed

    return prepare


def fit(init, learned, switched, *, episodes=EPISODES, epochs=PASSES):
    model = WireMemory(init) if learned else FixedSequence(init)
    data = datasets(init, episodes, shapes=SHAPES, prepare=sequences(init, switched))
    steps = train(model, data, init, epochs=epochs, batch=4)
    return (model if learned else model.model), steps


def evaluate(model, method, route, seed, *, observer=None):
    if method == "neutral":
        agent = Baseline()
    else:
        agent = (WireAgent if isinstance(model, WireMemory) else ValueAgent)(deepcopy(model), method, seed)
    bodies = [_body(route, name, seed, i) for i, name in enumerate(ROUTES[route])]
    visits = lifetime(
        agent,
        seed,
        bodies,
        horizon=2,
        grid=False,
        reward=True,
        baseline="neutral" if method == "neutral" else None,
        observer=observer,
    )
    return {"seed": seed, "route": route, "method": method, "visits": visits}


def measure(init, learned, switched):
    model, steps = fit(init, learned, switched)
    methods = METHODS if learned or switched else (*METHODS, "neutral")
    lives = []
    for route, offset in (("lab", 14000), ("generated", 14100)):
        first = offset + (init - 70) * 4
        lives.extend(evaluate(model, method, route, seed) for seed, method in product(range(first, first + 4), methods))
    return {
        "init": init,
        "learned": learned,
        "switched": switched,
        "updates": steps,
        "parameters": sum(w.size for w in model.weights),
        "lives": lives,
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    jobs = list(product(INITS, (True, False), (True, False)))
    run(args, jobs, measure, epochs=PASSES, episodes=EPISODES, shapes=SHAPES, routes=ROUTES)
