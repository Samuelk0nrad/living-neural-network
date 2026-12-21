"""Estimate local corrections to neural movement forecasts from recent real transitions."""

from collections import deque
from itertools import product
from pathlib import Path

import numpy as np

from ..transfer.model import SCALE
from . import screen, soft_planning
from .context import ContextAgent
from .core import advance
from .generalize import Baseline
from .lifetime import STEPS, visit_body
from .run import arguments, run

# Development grid. All corrections share the same history and frozen reward fit.
GRID = ("bias", "control", "residual", "lag", "linear", "acceleration", "rescale", "hidden")
MODES = (*GRID, "hybrid", "median", "affine")
LEARNED = ("wire", "pooled", "forward", "forward-all")
ADAPTIVE = ("bias", "control", "residual", "hidden", "hybrid")
CASES = {
    **{f"{mode}-{blend}": (mode, blend, 0.3) for mode, blend in product(GRID, (0.15, 0.5, 1.0))},
    **{f"drift-{p}": ("bias", 1.0, p) for p in (0.01, 1.0, 3.0, 10.0)},
    **{f"recent-{n}": ("bias", 1.0, 0.3, n) for n in (1, 2, 4, 6)},
    **{f"median-{n}": ("median", 1.0, 0.3, n) for n in (3, 8)},
    **{f"{mode}-p{p}": (mode, 1.0, p) for mode in ("hybrid", "affine") for p in (0.03, 0.3, 3.0)},
    **{f"hidden-p{p}": ("hidden", 1.0, p) for p in (0.03, 3.0)},
    **{f"{mode}-{rule}": (mode, rule, 0.3) for mode, rule in product(ADAPTIVE, ("wire", "pooled"))},
    **{f"{rule}-{n}": ("bias", rule, 0.3, n) for rule, n in product(("forward", "forward-all"), (4, 6, 8))},
}
REFERENCES = ("immediate", "zero")
# Retrospective shortlist from fit 330, including negative replication results.
EXPANDED = (
    "acceleration-0.5",
    "residual-0.5",
    "bias-0.15",
    "bias-1.0",
    "hidden-1.0",
    "recent-6",
    "median-8",
    "hybrid-p3.0",
    "hybrid-p0.3",
    "drift-3.0",
    "bias-wire",
    "hybrid-pooled",
    "hybrid-wire",
    "bias-pooled",
)
PROBES = ("bias-1.0", "bias-wire", "recent-6", "hybrid-pooled", "acceleration-0.5")


class MotionAgent(ContextAgent):
    """Refit a small linear map before planning. The imagined path never enters the fit."""

    def __init__(self, model, seed, mode, blend, penalty, window=None):
        super().__init__(model, "frozen", seed)
        if mode not in MODES or not 0 < penalty < np.inf:
            raise ValueError("Invalid motion calibration rule")
        self.learned = blend if blend in LEARNED else None
        if self.learned and mode not in ADAPTIVE:
            raise ValueError("Leave-one-out weighting requires residual targets")
        if self.learned in ("forward", "forward-all") and mode != "bias":
            raise ValueError("The forward check is for constant residuals")
        self.mode, self.blend, self.penalty = mode, 1.0 if self.learned else blend, penalty
        if not isinstance(self.blend, (int, float)) or not 0 < self.blend <= 1:
            raise ValueError("Expected a positive blend no greater than one")
        if window is not None and (type(window) is not int or not 1 <= window <= model.history):
            raise ValueError("The error window must fit inside the model history")
        self.records = deque(maxlen=model.history if window is None else window)

    def connect(self, sensors, motors):
        if self.shape != (sensors - 1, motors):
            self.records.clear()
        super().connect(sensors, motors)

    def _design(self, past, actions):
        """Return the neural prediction, local features and offset for the regression target."""
        dynamics = self.model.dynamics
        if self.mode in ("hidden", "hybrid"):
            prediction, cache = dynamics._forward(*dynamics._inputs(past, actions))
            x = cache[-1] / np.sqrt(dynamics.width)
            if self.mode == "hybrid":
                x = np.concatenate((x, np.ones_like(x[..., :1])), axis=-1)
            return SCALE * prediction, x, SCALE * prediction
        delta = dynamics.predict(past, actions)
        if self.mode == "rescale":
            return delta, delta[..., None] / SCALE, delta
        if self.mode == "affine":
            return delta, np.stack((delta / SCALE, np.ones_like(delta)), axis=-1), delta
        n, motors = actions.shape
        terms = [np.ones((n, 1))]
        if self.mode not in ("bias", "median"):
            terms.append(actions / np.sqrt(motors))
        if self.mode == "lag":
            terms.append(np.broadcast_to(past[..., -1, :motors], (n, motors)) / np.sqrt(motors))
        if self.mode in ("residual", "lag", "linear"):
            last = np.broadcast_to(past[..., -1, motors:], delta.shape)
            terms.append(last / np.sqrt(last.shape[1]))
        offset = delta
        if self.mode == "linear":
            offset = np.zeros_like(delta)
        elif self.mode == "acceleration":
            offset = SCALE * np.broadcast_to(past[..., -1, motors:], delta.shape)
        return delta, np.concatenate(terms, axis=1), offset

    def observe(self, action, change, *, before):
        # The input row and pretrained prediction both use the pre-action history.
        _, row, offset = self._design(self.past, action[None])
        error = np.clip((change[:-1] - offset) / SCALE, -4, 4)
        self.records.append((row[0].copy(), error[0]))
        super().observe(action, change, before=before)

    def fit_motion(self):
        if not self.records:
            return None
        x, y = (np.stack(col) for col in zip(*self.records, strict=True))
        if self.mode == "median":
            return np.median(y, axis=0, keepdims=True) * (len(y) / (len(y) + self.penalty))
        if x.ndim == 3:
            # One fit per anonymous wire, using the same regularization on each.
            x = x.swapaxes(0, 1)
            y = y.T[..., None]
        transposed = x.swapaxes(-1, -2)
        kernel = x @ transposed + self.penalty * np.eye(len(self.records))
        alpha = np.linalg.solve(kernel, y)
        fit = transposed @ alpha
        if self.learned:
            if self.learned in ("forward", "forward-all"):
                # Predict each observed error using only earlier rows of this window.
                denom = np.arange(1, len(y))[:, None] + self.penalty
                held_out = np.cumsum(y[:-1], axis=0) / denom
                y = y[1:]
            else:
                # A row's leave-one-out residual in kernel ridge regression equals
                # alpha_i / (K^-1)_ii. Fit a scalar blend on those predictions.
                diagonal = np.diagonal(np.linalg.inv(kernel), axis1=-2, axis2=-1)
                held_out = y - alpha / diagonal[..., None]
            axis = -2 if self.learned in ("wire", "forward") else None
            xy = np.sum(held_out * y, axis=axis, keepdims=True)
            xx = np.sum(held_out**2, axis=axis, keepdims=True)
            fit *= np.clip(xy / (xx + 0.01), 0, 1)
        return fit

    def predict(self, past, actions, fit):
        if fit is None:
            return self.model.dynamics.predict(past, actions)
        base, x, offset = self._design(past, actions)
        estimate = x @ fit if x.ndim == 2 else np.sum(x * fit[..., 0], axis=-1)
        return base + self.blend * ((offset - base) + SCALE * estimate)

    def forecasts(self, observation, candidates, *, horizon):
        if horizon < 1:
            raise ValueError("A forecast requires at least one decision")
        past, readings = self.past, observation[:-1]
        reward_fit = self.model.adjust(self.memory, self.past)
        fit = self.fit_motion()
        scores = np.empty((len(candidates), horizon))
        for t in range(horizon):
            delta = self.predict(past, candidates, fit)
            readings = readings + delta
            scores[:, t] = self.model.score(readings, reward_fit)
            if t + 1 < horizon:
                past = advance(past, candidates, delta)
        return scores


class ForecastCheck(ContextAgent):
    """Keep the original policy in charge. Other models only predict the issued command."""

    def __init__(self, model, seed):
        super().__init__(model, "frozen", seed)
        self.observers = {k: MotionAgent(model, seed, *CASES[k]) for k in PROBES}
        self.errors = {k: [] for k in ("immediate", *PROBES)}

    def connect(self, sensors, motors):
        super().connect(sensors, motors)
        for observer in self.observers.values():
            observer.connect(sensors, motors)

    def choose(self, observation, candidates, *, horizon, reward=True):
        action = super().choose(observation, candidates, horizon=horizon, reward=reward)
        self.forecast = {"immediate": self.model.dynamics.predict(self.past, action[None])[0]}
        for key, agent in self.observers.items():
            self.forecast[key] = agent.predict(agent.past, action[None], agent.fit_motion())[0]
        return action

    def observe(self, action, change, *, before):
        for key, predicted in self.forecast.items():
            self.errors[key].append(np.abs(change[:-1] - predicted).mean())
        super().observe(action, change, before=before)
        for observer in self.observers.values():
            observer.observe(action, change, before=before)


def visit(model, body, seed, variant, *, check=False):
    if check and variant != "immediate":
        raise ValueError("Forecast checks use the original policy")
    if check:
        agent = ForecastCheck(model, seed)
    elif variant == "immediate":
        agent = ContextAgent(model, "frozen", seed)
    elif variant == "zero":
        agent = Baseline()
    elif variant not in CASES:
        raise ValueError(f"Unknown motion calibration {variant!r}")
    else:
        agent = MotionAgent(model, seed, *CASES[variant])
    draws = soft_planning.commands(seed, body.motors, "none")
    outcome = visit_body(agent, body, draws, horizon=2, reward=True, last_reward=0)[0]
    if check:
        outcome["mae"] = {k: float(np.mean(v)) for k, v in agent.errors.items()}
    return outcome


def measure(init, variant, archives=soft_planning.ARCHIVES):
    model = soft_planning.load(init, archives)
    trials = [
        {
            "body": name,
            "seed": seed,
            **visit(model, screen.body(name, seed), seed, variant, check=variant == "immediate"),
        }
        for name, seed in product(screen.BODIES, screen.seeds(init))
    ]
    return {"init": init, "variant": variant, "trials": trials}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=soft_planning.ARCHIVES)
    args = parser.parse_args()
    jobs = [(i, k, args.archives) for k in (*REFERENCES, *EXPANDED) for i in screen.INITS]
    jobs.extend((screen.INITS[0], k, args.archives) for k in CASES if k not in EXPANDED)
    run(
        args,
        jobs,
        measure,
        bodies=screen.BODIES,
        steps=STEPS,
        lives=screen.LIVES,
        source="reach-zero",
        calibration="p0.001",
        exploration="none",
        horizon=2,
        cases=CASES,
        expanded=EXPANDED,
        checks=PROBES,
    )
