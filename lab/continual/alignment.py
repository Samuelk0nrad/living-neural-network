"""Intervene on gain assignment at inference with a single frozen model."""

from copy import deepcopy
from itertools import product

import numpy as np

from .channels import MaskedBody
from .context import ContextAgent, ContextPredictor, examples
from .core import train
from .data import SHAPES, datasets
from .goals import shifted_examples
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run
from .worlds import FAMILIES

MODES = ("aligned", "mean", "rotated")
UNITS = (1.0, 0.25)


class ScrambledBody(MaskedBody):
    """Only the observer sees a different order or choice of units."""

    def __init__(self, family, seed, scale):
        super().__init__(family, seed, 5, 3)
        self.order = np.random.default_rng([seed, 707]).permutation(5)
        self.scale = scale

    @property
    def observation(self):
        values = super().observation.copy()
        values[2:] *= self.scale
        return values[self.order]


class Intervention(ContextPredictor):
    """Leave training untouched. Intervene before fitting and querying the readout."""

    mode = "aligned"

    def _gain(self, past, sensors):
        gains, trace = super()._gain(past, sensors)
        if self.mode == "aligned":
            return gains, trace
        if past.ndim != 2:
            raise ValueError("Gain interventions are for frozen inference only")
        if self.mode == "mean":
            return np.full_like(gains, gains.mean()), trace
        if self.mode == "rotated":
            return np.roll(gains, 1, axis=0), trace
        raise ValueError(f"Unknown intervention {self.mode}")


def trial(model, family, seed, scale, mode):
    agent = ContextAgent(deepcopy(model), "frozen", seed)
    agent.model.mode = mode
    body = ScrambledBody(family, seed, scale)
    draws = schedule(seed, 0, body.motors, STEPS, grid=False)
    scores, _ = visit_body(agent, body, draws, horizon=2, reward=True, last_reward=0)
    return {"body": family, "seed": seed, "scale": scale, "mode": mode, **scores}


def measure(init):
    model = Intervention(init, weighted=True)
    data = datasets(init, 4096, shapes=SHAPES, prepare=shifted_examples(examples, init))
    updates = train(model, data, init, epochs=8)
    first = 12000 + (init - 50) * 4
    return {
        "init": init,
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "trials": [trial(model, *args) for args in product(FAMILIES, range(first, first + 4), UNITS, MODES)],
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        [(i,) for i in range(50, 56)],
        measure,
        families=FAMILIES,
        modes=MODES,
        units=UNITS,
        episodes=4096,
        epochs=8,
    )
