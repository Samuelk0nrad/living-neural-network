"""Change how sensor units vary during pretraining, holding physics and rewards fixed."""

from copy import deepcopy
from itertools import product

import numpy as np

from .alignment import ScrambledBody
from .context import ContextAgent, ContextPredictor, examples
from .core import train
from .data import SHAPES, datasets
from .generalize import PUBLIC, Baseline, make_body
from .goals import shifted_examples
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run
from .worlds import FAMILIES

TESTS = ("original", "quarter", "random")


def multipliers(rng, shape):
    return np.exp(rng.uniform(-np.log(4), np.log(4), shape))


def in_varied_units(prepare, init):
    """Use one scale per wire and trajectory, after the physical reward was computed."""

    def change(observations, actions, rewards, history):
        n, _, sensors = observations.shape
        rng = np.random.default_rng([init, 708, sensors, actions.shape[-1]])
        factors = multipliers(rng, (n, 1, sensors))
        factors[rng.random(factors.shape) < 0.5] = 1.0
        return prepare(observations * factors, actions, rewards, history)

    return change


class UnitBody(ScrambledBody):
    def __init__(self, family, seed, test):
        if test not in TESTS:
            raise ValueError(f"Unknown test {test}")
        super().__init__(family, seed, 0.25 if test == "quarter" else 1.0)
        self.units = multipliers(np.random.default_rng([seed, 709]), 5) if test == "random" else 1.0

    @property
    def observation(self):
        return super().observation * self.units


def visit(model, body, seed):
    commands = schedule(seed, 0, body.motors, STEPS, grid=False)
    if model is None:
        agent = Baseline()
        commands = [(False, u, candidates) for _, u, candidates in commands]
    else:
        agent = ContextAgent(deepcopy(model), "frozen", seed)
    return visit_body(agent, body, commands, horizon=2, reward=True, last_reward=0)[0]


def measure(init, varied):
    model = ContextPredictor(init, weighted=True)
    prepare = in_varied_units(examples, init) if varied else examples
    data = datasets(init, 4096, shapes=SHAPES, prepare=shifted_examples(prepare, init))
    updates = train(model, data, init, epochs=8)
    first = 13000 + (init - 60) * 4
    trials = [
        {"body": name, "seed": seed, "test": test, **visit(model, UnitBody(name, seed, test), seed)}
        for name, seed, test in product(FAMILIES, range(first, first + 4), TESTS)
    ]
    native = []
    for name, seed in product(PUBLIC, range(first + 100, first + 104)):
        body = make_body(name, seed)
        neutral = visit(None, deepcopy(body), seed)
        native.append({"body": name, "seed": seed, "neutral": neutral, **visit(model, body, seed)})
    return {
        "init": init,
        "varied": varied,
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "trials": trials,
        "native": native,
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    jobs = list(product(range(60, 66), (False, True)))
    run(args, jobs, measure, families=FAMILIES, tests=TESTS, public=list(PUBLIC), episodes=4096, epochs=8)
