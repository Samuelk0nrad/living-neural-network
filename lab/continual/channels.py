"""Cross the number of visible sensors and active motors on identical goal reversals."""

from copy import deepcopy
from itertools import product

import numpy as np

from .condition import fit
from .context import ContextAgent
from .goals import _ScoredBody
from .lifetime import STEPS, GeneratedBody, schedule, visit_body
from .run import arguments, run
from .value import ValueAgent
from .worlds import FAMILIES as DEVELOPMENT

FAMILIES = ("slide", "contact")
LAYOUTS = tuple(product((2, 5), (2, 3)))


class MaskedBody:
    """Hold the entire physical system fixed while changing its external interface."""

    def __init__(self, family, seed, sensors, motors):
        if family not in DEVELOPMENT or (sensors, motors) not in LAYOUTS:
            raise ValueError("This test uses the development families and four interfaces")
        self.sensors, self.motors = sensors, motors
        self.body = _ScoredBody(GeneratedBody(family, seed, sensors=5, motors=3), "reversal", seed)

    @property
    def observation(self):
        return self.body.observation[: self.sensors]

    @property
    def crashes(self):
        return self.body.crashes

    def step(self, action):
        command = np.zeros(3)
        command[: self.motors] = action
        return self.body.step(command)


def draws(seed, motors):
    # A two-motor controller gets the same proposals with the third coordinate removed.
    return [(e, a[:motors], u[:, :motors]) for e, a, u in schedule(seed, 0, 3, STEPS, grid=False)]


def trial(model, temporary, name, seed, sensors, motors):
    cls = ContextAgent if temporary else ValueAgent
    agent = cls(deepcopy(model), "slow", seed)
    body = MaskedBody(name, seed, sensors, motors)
    scores, _ = visit_body(agent, body, draws(seed, motors), horizon=2, reward=True, last_reward=0)
    return {
        "seed": seed,
        "body": name,
        "sensors": sensors,
        "motors": motors,
        **scores,
        "quarter3": float(np.mean(body.body.scores[100:150])),
        "quarter4": float(np.mean(body.body.scores[150:])),
    }


def measure(init, temporary):
    model, steps = fit(init, temporary=temporary, varied=True)
    first = 10200 + (init - 30) * 4
    return {
        "init": init,
        "temporary": temporary,
        "updates": steps,
        "trials": [
            trial(model, temporary, name, seed, *shape)
            for name, seed, shape in product(FAMILIES, range(first, first + 4), LAYOUTS)
        ],
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    jobs = list(product(range(30, 36), (False, True)))
    run(args, jobs, measure, families=FAMILIES, layouts=LAYOUTS, episodes=4096, epochs=8)
