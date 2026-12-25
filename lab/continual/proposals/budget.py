"""Change how many commands the shared model forecasts before each decision."""

from dataclasses import dataclass

import numpy as np

from ..attention import transfer_audit
from ..trust import scoring
from . import controller, fit, headroom, native, spec, visits

SMALL = tuple("eleven-" + k for k in ("baseline", *fit.PRIMARY))
WIDE = {"wide40": 20, "wide128": 108}
CASES = (*SMALL, *WIDE)
STREAM = 11016
OUTPUT = spec.DATA / "budgets.npz"
CACHE = spec.CACHE / "budgets"


@dataclass(frozen=True)
class Controller(controller.Controller):
    treatment: str

    def make_agent(self, seed):
        return Agent(self, seed)


class Agent(controller.Agent):
    def __init__(self, parent, seed):
        super().__init__(parent, seed)
        self.reduced = parent.treatment in SMALL
        self.extra = WIDE.get(parent.treatment, 0)
        self.draws = np.random.default_rng([seed, STREAM])

    def width(self, n):
        return super().width(n) + self.extra

    def plan(self, before, base):
        if not self.extra:
            return super().plan(before, base)
        if self.pending is not None:
            raise ValueError("An issued command needs an observation")
        # Draw the entire nested bank in both wider controls to retain matching prefixes.
        options = headroom.widen(base, self.draws)[: self.width(len(base))]
        future, adjustment = transfer_audit.forecast(self, before, options)
        menu = np.ones((len(options), 5))
        menu[:, 1:3] = self.model._features(future, adjustment[2])[0]
        menu[:, 3:] = transfer_audit.score(self.model, adjustment, future)
        return options, menu, future[:, 0], adjustment


def load(init, name):
    if name in fit.CASES:
        return controller.load(init, name)
    if name not in (*CASES, "split"):
        raise ValueError("Unregistered forecast budget")
    case = name.removeprefix("eleven-") if name in SMALL else "baseline"
    main, digest = controller.load(init, case)
    return Controller(main.rank, "split" if name == "split" else case, main.weights, name), scoring.key(
        digest, name, str(STREAM)
    )


def calls(name):
    return 2750 if name in SMALL else 5000 + 250 * WIDE.get(name, 0)


STUDY = native.Study(CACHE, OUTPUT, CASES, visits.P.seeds, load, calls)
read = STUDY.read

if __name__ == "__main__":
    STUDY.main(__doc__)
