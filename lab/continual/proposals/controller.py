"""A causal two-stage menu builder. Every forecast is used once and selection sees the complete menu."""

from dataclasses import dataclass

import numpy as np

from ..attention import transfer_audit
from ..trust import scoring
from . import fit, policy, spec

NOISE = 11006


@dataclass(frozen=True)
class Controller:
    rank: scoring.Controller
    case: str
    weights: dict

    def make_agent(self, seed):
        return Agent(self, seed)


def load(init, case):
    w, key = fit.load(init, case)
    return Controller(spec.rank(init)[0], case, w), key


class Agent(scoring.Agent):
    reduced = False

    def __init__(self, controller, seed):
        super().__init__(controller.rank.net, controller.rank.rule, seed)
        self.case = controller.case
        self.generator = controller.weights
        self.noise = np.random.default_rng([seed, NOISE])

    def connect(self, sensors, motors):
        if self.shape != (sensors - 1, motors):
            self.commands = np.zeros((16, motors))
        super().connect(sensors, motors)

    def plan(self, before, base):
        if self.pending is not None:
            raise ValueError("An issued command needs an observation")
        k, m = base.shape
        idx = policy.probe_indices(k)
        if self.case == "baseline":
            if self.reduced:
                base = base[sorted([*idx, 5, k // 2 + 5])]
            return base, *self.predict(before, base)
        solo = self.case == "solo"
        probes = base[:1] if solo else base[idx]
        noise = self.noise.uniform(-1, 1, (1, k - len(probes), m))
        if self.case in ("uniform", "corners") or solo or self.case.startswith("direct-"):
            added = (
                np.where(noise < 0, -1.0, 1.0)
                if self.case == "corners"
                else noise
                if self.case == "uniform"
                else policy.extra(
                    fit.source(self.case),
                    self.generator,
                    self.history[None],
                    self.commands[None],
                    None,
                    None,
                    None,
                    noise,
                )
            )
            options = np.concatenate((probes, added[0, :2] if self.reduced else added[0]))
            return options, *self.predict(before, options)
        menu, first, adjustment = self.predict(before, probes)
        scores = self.rule.scores(self.history[None], menu[None])[:, :9]
        if self.case == "split":
            added = base[[j for j in range(k) if j not in idx]]
        else:
            added = policy.extra(
                self.case,
                self.generator,
                self.history[None],
                self.commands[None],
                probes[None],
                menu[None, :9, 1:],
                scores,
                noise,
            )[0]
        if self.reduced:
            added = added[:2]
        future, _ = transfer_audit.forecast(self, before, added, adjustment=adjustment)
        later = menu[9 : 9 + len(added)]
        later[:, 0] = 1
        later[:, 1:3] = self.model._features(future, adjustment[2])[0]
        later[:, 3:] = transfer_audit.score(self.model, adjustment, future)
        options = np.concatenate((probes, added))
        predictions = np.concatenate((first, future[:, 0]))
        if self.case == "split":
            # Restore the original tie order, too.
            order = np.argsort(idx + [j for j in range(k) if j not in idx])
            options = options[order]
            menu[:k] = menu[order]
            predictions = predictions[order]
        return options, menu, predictions, adjustment

    def width(self, n):
        return 11 if self.reduced else n

    def choose(self, observation, candidates, *, horizon, reward=True):
        if horizon != 2 or not reward:
            raise ValueError("Expected the two-step Rank controller")
        options, menu, first, adjustment = self.plan(observation, candidates)
        j = int(self.rule.index(self.history[None], menu[None])[0])
        if len(options) != self.width(len(candidates)) or j >= len(options):
            raise ValueError("Different proposal budget or invalid choice")
        self.last_options = options.copy()
        self.last_menu = menu
        self.last_index = j
        self.pending = (options[j].copy(), first[j], menu[j, 1::2], adjustment)
        return options[j].copy()

    def observe(self, action, change, *, before):
        super().observe(action, change, before=before)
        self.commands[:-1] = self.commands[1:]
        self.commands[-1] = action
