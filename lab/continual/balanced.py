"""Can centering the shared gain scores prevent saturation and improve control?"""

from copy import copy, deepcopy
from itertools import product

import numpy as np

from .context import ContextAgent, examples
from .core import train
from .data import SHAPES, datasets
from .generalize import make_body
from .goals import shifted_examples
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run
from .units import TESTS, UnitBody
from .units import visit as reference_visit
from .wire_probe import EPISODES, LIVES, NATIVE, PASSES, WireProbe
from .worlds import FAMILIES

INITS = range(150, 156)
MODES = ("motion", "reward")


def center(values):
    """The last axis contains the visible wires of one example."""
    return values - values.mean(axis=-1, keepdims=True)


class BalancedProbe(WireProbe):
    def __init__(self, seed, mode, centered, **kwargs):
        super().__init__(seed, mode, **kwargs)
        self.centered = centered
        self.gains = None

    def _gain_values(self, logits):
        return super()._gain_values(center(logits) if self.centered else logits)

    def _gain_backward(self, gain, dg):
        # The transpose of the centering operation is itself. Apply it after
        # differentiating tanh, independently on each training example.
        grad = super()._gain_backward(gain, dg)
        return center(grad) if self.centered else grad

    def adjust(self, memory, past=None):
        adjustment = super().adjust(memory, past)
        if self.gains is not None:
            self.gains.append(adjustment[-1][:, 0].copy())
        return adjustment


def gain_stats(samples):
    """One row per planning call, independent of the number of proposals."""
    values = np.stack(samples)
    return {
        "plans": len(values),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "span": float(np.ptp(values, axis=-1).mean()),
        "near_limit": float(np.mean((values < 0.01) | (values > 1.99))),
    }


def visit(model, body, seed):
    # Each controller has private observation memory and logging. Parameters
    # can be shared because the evaluation freezes every weight.
    agent = ContextAgent(copy(model), "frozen", seed)
    agent.model.gains = []
    commands = schedule(seed, 0, body.motors, STEPS, grid=False)
    scores, _ = visit_body(agent, body, commands, horizon=2, reward=True, last_reward=0)
    return {**scores, "gain": gain_stats(agent.model.gains)}


def fit(init, mode, centered, *, episodes=EPISODES, epochs=PASSES):
    model = BalancedProbe(init, mode, centered)
    data = datasets(init, episodes, shapes=SHAPES, prepare=shifted_examples(examples, init))
    updates = train(model, data, init, epochs=epochs)
    return model, updates


def evaluate(model, init, updates):
    first = 22000 + (init - INITS.start) * LIVES
    trials = [
        {"body": name, "seed": seed, "test": test, **visit(model, UnitBody(name, seed, test), seed)}
        for name, seed, test in product(FAMILIES, range(first, first + LIVES), TESTS)
    ]
    native = []
    for name, seed in product(NATIVE, range(first + 100, first + 100 + LIVES)):
        body = make_body(name, seed)
        neutral = reference_visit(None, deepcopy(body), seed)
        native.append({"body": name, "seed": seed, "neutral": neutral, **visit(model, body, seed)})
    return {
        "init": init,
        "mode": model.mode,
        "centered": model.centered,
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "trials": trials,
        "native": native,
    }


def measure(init, mode, centered):
    model, updates = fit(init, mode, centered)
    views = (model, model.diagnostic()) if mode == "reward" else (model,)
    return [evaluate(view, init, updates) for view in views]


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        list(product(INITS, MODES, (False, True))),
        measure,
        flatten=True,
        families=FAMILIES,
        tests=TESTS,
        public=NATIVE,
        episodes=EPISODES,
        epochs=PASSES,
        shapes=SHAPES,
        diagnostic="reversed",
    )
