"""Online reward scoring using only observations, forecasts and previous feedback."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from ..attention import transfer_audit
from ..context import ContextAgent
from . import relative, sequence, spec, switch

FAMILIES = (switch, sequence, relative)
PLANS = {"switch-replan2": 2, "switch-replan10": 10}
LEARNED = (*switch.CASES, *sequence.CASES, *relative.CASES)
CONSTANTS = ("fixed", "extended")
RULES = ("original", "prior", *CONSTANTS, "recent", *LEARNED, *PLANS)


def method(case):
    name = "switch-value" if case in PLANS else case
    for family in FAMILIES:
        if name in family.CASES:
            return family, name
    raise ValueError(f"Unknown learned method {case!r}")


def endpoints(menu):
    return (menu[..., 1] + menu[..., 2]) * 0.5, (menu[..., 3] + menu[..., 4]) * 0.5


def recent(history):
    """Use only the last eight completed forecast errors. Ties keep the prior."""
    valid = history[:, -8:, :1]
    error = (history[:, -8:, 2:4] - history[:, -8:, 1:2]) * valid
    centered = error - valid * error.sum(1, keepdims=True) / valid.sum(1, keepdims=True).clip(min=1)
    cost = (centered * centered).sum(1)
    return cost[:, 1] < cost[:, 0]


def choose(menu, scores):
    return np.where(menu[..., 0] > 0, scores, -np.inf).argmax(axis=-1)


@dataclass(frozen=True)
class Rule:
    case: str
    weights: dict

    def scores(self, history, menu):
        if self.case in (*LEARNED, *PLANS):
            family, name = method(self.case)
            return family.scores(name, self.weights, history, menu)
        prior, live = endpoints(menu)
        if self.case == "prior":
            return prior
        if self.case == "original":
            return live
        if self.case in CONSTANTS:
            w = self.weights["weight"]
            return (1.0 - w) * prior + w * live
        if self.case == "recent":
            return np.where(recent(history)[:, None], live, prior)
        raise ValueError("Unknown estimator")

    def index(self, history, menu):
        return choose(menu, self.scores(history, menu))


def path(init, case):
    if case not in RULES:
        raise ValueError("Unexpected post-training rule")
    return spec.CACHE / str(init) / (case + ".npz")


def key(digest, case, weights_hash):
    return hashlib.sha256(f"{digest}:{case}:{weights_hash}".encode()).hexdigest()


def load(init, case, digest):
    if case in ("original", "prior", "recent"):
        return Rule(case, {}), digest
    file = path(init, case)
    record = json.loads(file.with_suffix(".json").read_text())
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    if (init, case, digest, sha) != (record["init"], record["case"], record["base"], record["sha256"]):
        raise ValueError("Post-training weights do not match this recipe or base network")
    with np.load(file, allow_pickle=False) as data:
        weights = dict(data)
    if not weights or not all(np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Invalid numeric checkpoint")
    return Rule(case, weights), key(digest, case, sha)


@dataclass(frozen=True)
class Controller:
    net: object
    rule: Rule

    def make_agent(self, seed):
        return Agent(self.net, self.rule, seed)


class Agent(ContextAgent):
    """Attach the pending forecast to the command sent, and finalize it on observation."""

    def __init__(self, net, rule, seed):
        super().__init__(net, "frozen", seed)
        self.rule = rule

    def connect(self, sensors, motors):
        if self.shape != (sensors - 1, motors):
            self.history = np.zeros((spec.PAST, len(spec.FIELDS)))
            self.pending = None
        super().connect(sensors, motors)

    def predict(self, observation, candidates):
        if len(candidates) > spec.WIDTH:
            raise ValueError("Cannot truncate a command menu")
        predicted, fit = transfer_audit.forecast(self, observation, candidates)
        live = transfer_audit.score(self.model, fit, predicted)
        prior = self.model._features(predicted, fit[2])[0]
        menu = np.zeros((spec.WIDTH, len(spec.COLUMNS)))
        menu[: len(candidates), 0] = 1
        menu[: len(candidates), 1:3] = prior
        menu[: len(candidates), 3:] = live
        return menu, predicted[:, 0], fit

    def choose(self, observation, candidates, *, horizon, reward=True):
        if horizon != 2 or self.pending is not None:
            raise ValueError("Expected one two-step menu per completed action")
        menu, first, fit = self.predict(observation, candidates)
        j = int(self.rule.index(self.history[None], menu[None])[0])
        self.last_menu = menu
        self.last_index = j
        self.pending = (candidates[j].copy(), first[j], menu[j, 1::2], fit)
        return candidates[j].copy()

    def observe(self, action, change, *, before):
        if self.pending is None or not np.array_equal(action, self.pending[0]):
            raise ValueError("The completed action must match the pending prediction")
        _, first, forecast, fit = self.pending
        after = change + before
        # The previous fit has seen neither the new reading nor its reward.
        x = after[None, :-1]
        prior = self.model._features(x, fit[2])[0][0]
        live = self.model.score(x, fit)[0]
        self.history[:-1] = self.history[1:]
        self.history[-1] = (
            1,
            after[-1],
            *forecast,
            prior,
            live,
            np.sqrt(np.mean((first - x[0]) ** 2)),
            np.sqrt(np.mean((first - before[:-1]) ** 2)),
        )
        self.pending = None
        super().observe(action, change, before=before)
