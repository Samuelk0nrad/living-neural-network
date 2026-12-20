"""Offline rates fitted from held-forward generated episodes."""

from __future__ import annotations

import numpy as np

from .core import transitions

RATE_MIN = 1e-6
RATE_MAX = 1e-2


def _episode_rows(observations, actions, history):
    past, action, delta = transitions(observations, actions, history)
    count, steps = actions.shape[:2]
    shape = (count, steps)
    return past.reshape(*shape, *past.shape[1:]), action.reshape(*shape, -1), delta.reshape(*shape, -1)


def _query_rate_gradient(model, support, query, rates):
    """Return query loss and d(loss)/d(log rate) under a first-order inner step."""
    sp, sa, sd = support
    qp, qa, qd = query
    _, support_grad = model.loss_and_gradients(sp, sa, sd)
    # Calibrated.observe starts fresh Adam state. Its first bias-corrected
    # direction is g / (abs(g) + epsilon), independently for each tensor.
    adam_epsilon = 1e-8 / np.sqrt(1 - 0.999)
    direction = [grad / (np.abs(grad) + adam_epsilon) for grad in support_grad]
    original = [weight.copy() for weight in model.weights]
    try:
        for weight, step, rate in zip(model.weights, direction, rates, strict=True):
            weight -= rate * step
        query_loss, query_grad = model.loss_and_gradients(qp, qa, qd)
    finally:
        for weight, saved in zip(model.weights, original, strict=True):
            weight[...] = saved
    # d W' / d log(rate_i) = -rate_i * first-Adam-direction_i.
    derivative = np.array(
        [-float(np.vdot(qg, step)) * rate for qg, step, rate in zip(query_grad, direction, rates, strict=True)]
    )
    return float(query_loss), derivative


def fit_rates(model, training, seed, *, per_tensor):
    """Fit bounded rates using disjoint early support and later query rows per episode."""
    observations, actions = training
    if observations.ndim != 3 or actions.ndim != 3 or observations.shape[0] != actions.shape[0]:
        raise ValueError("training must contain aligned episode observation and command arrays")
    if observations.shape[1] != actions.shape[1] + 1 or len(actions) < 1 or actions.shape[1] < 4:
        raise ValueError("episodes need one terminal observation and at least four commands")
    rows = _episode_rows(observations, actions, model.history)
    episodes, steps = actions.shape[:2]
    split = max(1, steps // 2)
    rng = np.random.default_rng(seed)
    # A small deterministic sample keeps this calibration cheap for large datasets.
    selected = rng.permutation(episodes)[: min(64, episodes)]
    rates = np.full(len(model.weights), 1e-4)
    for _ in range(24):
        derivative = np.zeros(len(rates))
        for index in selected:
            support = tuple(column[index, :split] for column in rows)
            query = tuple(column[index, split:] for column in rows)
            _, grad = _query_rate_gradient(model, support, query, rates)
            derivative += grad
        derivative /= len(selected)
        if not per_tensor:
            derivative[:] = derivative.mean()
        # Normalize the hypergradient so the bounded log-rate search is stable.
        derivative /= max(float(np.max(np.abs(derivative))), 1e-12)
        rates *= np.exp(np.clip(-0.15 * derivative, -0.15, 0.15))
        rates = np.clip(rates, RATE_MIN, RATE_MAX)
    if not per_tensor:
        rates[:] = rates.mean()
    return rates


class Calibrated:
    """Latest-32 online updates using rates learned offline from generated episodes."""

    WINDOW = 32

    def __init__(self, model, method, seed, *, rate=None, rates):
        del seed
        if method not in ("learned_scalar", "learned_tensor"):
            raise ValueError(f"Unknown calibrated method: {method}")
        values = np.asarray(rates, dtype=float)
        if values.shape != (len(model.weights),) or not np.isfinite(values).all():
            raise ValueError("rates must provide one finite value per model weight")
        if np.any(values < RATE_MIN) or np.any(values > RATE_MAX):
            raise ValueError(f"rates must be in [{RATE_MIN}, {RATE_MAX}]")
        if method == "learned_scalar" and not np.all(values == values[0]):
            raise ValueError("learned_scalar requires one shared rate")
        self.model, self.method = model, method
        self.rates = values.copy()
        if rate is not None:
            if not np.isfinite(rate) or not RATE_MIN <= rate <= RATE_MAX:
                raise ValueError("rate is outside the supported bounds")
            self.rates[:] = rate
        self.mean = [np.zeros_like(w) for w in model.weights]
        self.square = [np.zeros_like(w) for w in model.weights]
        self.steps = 0
        self.rows = []

    def observe(self, past, action, change):
        row = tuple(np.asarray(x, dtype=float).copy() for x in (past, action, change))
        if not all(np.isfinite(x).all() for x in row):
            raise ValueError("transition values must be finite")
        if len(self.rows) == self.WINDOW:
            self.rows.pop(0)
        self.rows.append(row)
        shape = tuple(x.shape for x in row)
        batch = [item for item in self.rows if tuple(x.shape for x in item) == shape]
        _, gradients = self.model.loss_and_gradients(*(np.stack([item[i] for item in batch]) for i in range(3)))
        self.steps += 1
        correction = np.sqrt(1 - 0.999**self.steps) / (1 - 0.9**self.steps)
        for weight, mean, square, grad, rate in zip(
            self.model.weights, self.mean, self.square, gradients, self.rates, strict=True
        ):
            mean *= 0.9
            mean += 0.1 * grad
            square *= 0.999
            square += 0.001 * grad**2
            weight -= rate * correction * mean / (np.sqrt(square) + 1e-8)
