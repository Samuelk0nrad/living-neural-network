"""Compare motion and reward history as inputs to the same learned wire weights."""

from copy import copy, deepcopy
from itertools import product

import numpy as np

from .context import ContextPredictor, examples
from .core import train
from .data import SHAPES, datasets
from .generalize import make_body
from .goals import shifted_examples
from .run import arguments, run
from .units import TESTS, UnitBody, visit
from .worlds import FAMILIES

INITS = range(90, 96)
EPISODES = 4096
PASSES = 8
LIVES = 4
NATIVE = ("tracker", "arm")
DIAGNOSTICS = {"motion": "magnitude", "reward": "reversed"}


def reward_products(memory):
    """Time-resolved products of standardized past readings and rewards.

    The last column marks completed outcomes, including genuine zero scores.
    Center relative to the most recent outcome first so constant decimal inputs
    produce exactly zero even when averaging over a partially filled history.
    """
    valid = memory[..., -1:]
    count = np.maximum(1, valid.sum(axis=-2, keepdims=True))
    values = memory[..., :-1]
    shifted = (values - values[..., -1:, :]) * valid
    centered = shifted - valid * shifted.sum(axis=-2, keepdims=True) / count
    std = np.sqrt((centered**2).sum(axis=-2, keepdims=True) / count)
    z = np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)
    return z[..., :-1] * z[..., -1:]


class WireProbe(ContextPredictor):
    """Change only the evidence entering the existing trainable gain."""

    _batch_products = None

    def __init__(self, seed, mode, **kwargs):
        if mode not in DIAGNOSTICS:
            raise ValueError("Train either motion or reward weighting")
        super().__init__(seed, weighted=True, **kwargs)
        self.mode = mode

    def diagnostic(self):
        """Share the trained weights for an evaluation-only input intervention."""
        probe = copy(self)
        probe.mode = DIAGNOSTICS[self.mode]
        return probe

    def _gain(self, past, sensors):
        inputs = past if self._batch_products is None else self._batch_products
        return super()._gain(inputs, sensors)

    def loss_and_gradients(self, packed, actions, target):
        if self.mode == "motion":
            return super().loss_and_gradients(packed, actions, target)
        if self.mode != "reward":
            raise ValueError("Input interventions are for frozen evaluation only")

        # ContextPredictor._gain receives only the motion history during training.
        # A shallow view shares all parameters but keeps this batch's observed
        # context local. The dynamics and regression receive the original inputs.
        batch = copy(self)
        split = actions.shape[-1] + target.shape[-1] - 1
        batch._batch_products = reward_products(packed[:, :-1, split:])
        return ContextPredictor.loss_and_gradients(batch, packed, actions, target)

    def adjust(self, memory, past=None):
        """Only the gain sees the intervention. Fit the original real outcomes."""
        if self.mode == "motion":
            return super().adjust(memory, past)
        if self.mode == "reward":
            return super().adjust(memory, reward_products(memory))
        valid = memory[:, -1].astype(bool)
        if self.mode == "reversed":
            altered = memory.copy()
            altered[valid, -2] = memory[valid, -2][::-1]
            return super().adjust(memory, reward_products(altered))
        if self.mode == "magnitude":
            motion = past[:, -(memory.shape[-1] - 2) :]
            rms = np.sqrt((motion[valid] ** 2).sum(axis=0) / max(1, valid.sum()))
            return super().adjust(memory, valid[:, None] * rms)
        raise ValueError(f"Unknown mode {self.mode}")


def fit(init, mode, *, episodes=EPISODES, epochs=PASSES):
    model = WireProbe(init, mode)
    data = datasets(init, episodes, shapes=SHAPES, prepare=shifted_examples(examples, init))
    updates = train(model, data, init, epochs=epochs)
    return model, updates


def evaluate(model, init, updates):
    first = 16000 + (init - INITS.start) * LIVES
    trials = [
        {"body": name, "seed": seed, "test": test, **visit(model, UnitBody(name, seed, test), seed)}
        for name, seed, test in product(FAMILIES, range(first, first + LIVES), TESTS)
    ]
    native = []
    for name, seed in product(NATIVE, range(first + 100, first + 100 + LIVES)):
        body = make_body(name, seed)
        neutral = visit(None, deepcopy(body), seed)
        native.append({"body": name, "seed": seed, "neutral": neutral, **visit(model, body, seed)})
    return {
        "init": init,
        "mode": model.mode,
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "trials": trials,
        "native": native,
    }


def measure(init, mode):
    model, updates = fit(init, mode)
    return [evaluate(view, init, updates) for view in (model, model.diagnostic())]


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        list(product(INITS, DIAGNOSTICS)),
        measure,
        flatten=True,
        families=FAMILIES,
        tests=TESTS,
        public=NATIVE,
        episodes=EPISODES,
        epochs=PASSES,
        shapes=SHAPES,
        diagnostics=DIAGNOSTICS,
    )
