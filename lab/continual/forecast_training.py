"""Train the existing motion and reward predictor through longer imagined sequences."""

import numpy as np

from ..transfer.model import SCALE
from . import balanced
from .context import examples
from .core import advance, train
from .data import LENGTH, SHAPES, datasets
from .goals import shifted_examples


def blocks(horizon):
    """Start each forecast at a real history. No block straddles a generated episode."""
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("Expected a positive integer horizon")

    def prepare(observations, actions, rewards, history):
        if actions.shape[1] % horizon:
            raise ValueError("Each episode must contain whole forecast blocks")
        arrays = examples(observations, actions, rewards, history)
        return tuple(x.reshape(-1, horizon, *x.shape[1:]) for x in arrays)

    return prepare


class ForecastLoss:
    """One readout correction from real evidence, shared by every future endpoint."""

    def __init__(self, model, horizon, discount=1.0):
        if not isinstance(horizon, int) or horizon < 1 or not 0 < discount <= 1:
            raise ValueError("Expected a positive horizon and discount in (0, 1]")
        self.model, self.weights = model, model.weights
        self.horizon = horizon
        weight = np.power(float(discount), np.arange(horizon))
        self.mix = weight / weight.sum()

    def loss_and_gradients(self, packed, actions, target):
        if any(x.shape[:2] != (len(actions), self.horizon) for x in (packed, actions, target)):
            raise ValueError("Histories, actions and labels must cover the same horizon")
        motors = actions.shape[-1]
        split = motors + target.shape[-1] - 1
        past = packed[:, 0, :-1, :split]
        now = packed[:, 0, -1, motors:split]
        memory = packed[:, 0, :-1, split:]
        dynamics = self.model.dynamics
        changes, caches = [], []
        state = past
        for t in range(self.horizon):
            delta, cache = dynamics._forward(state, actions[:, t])
            changes.append(delta)
            caches.append(cache)
            if t + 1 < self.horizon:
                state = advance(state, actions[:, t], SCALE * delta)

        # Both motion and reward are evaluated at every step from the same
        # prefix. All the later recorded sensor histories are deliberately unused.
        endpoints = np.cumsum(changes, axis=0)
        observed = np.cumsum(target[..., :-1], axis=1)
        loss = 0.0
        direct = np.empty_like(endpoints)
        gradients = [np.zeros_like(w) for w in self.weights]
        for t, weight in enumerate(self.mix):
            value, back, readout = self.model._endpoint_loss(
                past, now, memory, endpoints[t], observed[:, t], target[:, t, -1]
            )
            loss += weight * value
            direct[t] = weight * back
            for total, g in zip(gradients[len(dynamics.weights) :], readout, strict=True):
                total += weight * g

        # A change affects all subsequent endpoints through the cumulative sum.
        # It also enters future histories. Undo the shift of the surviving
        # frames, and differentiate the appended frame through its clipping.
        future = np.zeros_like(past)
        cumulative = np.zeros_like(changes[0])
        for t in reversed(range(self.horizon)):
            cumulative += direct[t]
            from_history = future[:, -1, motors:] * (np.abs(changes[t]) < 4)
            physical, prior = dynamics._backward(caches[t], cumulative + from_history, with_history=True)
            prior[:, 1:] += future[:, :-1]
            future = prior
            for total, g in zip(gradients[: len(dynamics.weights)], physical, strict=True):
                total += g
        return float(loss), gradients


def fit(init, *, horizon=4, discount=1.0, penalty=0.01, episodes=4096, epochs=8, width=48, history=8, reached=False):
    if horizon not in (1, 2, 4, 8, 16, 32) or episodes * LENGTH % (128 * len(SHAPES)):
        raise ValueError("Expected complete sequences and 128 measured transitions per batch")
    model = balanced.BalancedProbe(init, "motion", True, width=width, history=history, penalty=penalty)
    if reached:
        from .diverse_training import augment

        pairs = datasets(init, episodes, history=history, shapes=SHAPES, prepare=augment(init, "future"))
        data = [tuple(x.reshape(-1, horizon, *x.shape[2:]) for x in group) for group in pairs]
    else:
        data = datasets(init, episodes, history=history, shapes=SHAPES, prepare=shifted_examples(blocks(horizon), init))
    steps = train(ForecastLoss(model, horizon, discount), data, init, epochs=epochs, batch=128 // horizon)
    return model, steps
