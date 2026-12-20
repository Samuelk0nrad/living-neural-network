"""Causal meta-plasticity rules that learn how strongly to update a predictor."""

from __future__ import annotations

import numpy as np

META_METHODS = {
    "hyper": "Bounded scalar learning rate adapted by next-transition gradient alignment.",
    "gate": "Learned logistic update gate trained by delayed next-transition gradient alignment.",
}


def _dot(left, right):
    return sum(float(np.vdot(a, b)) for a, b in zip(left, right, strict=True))


def _norm(parts):
    return float(np.sqrt(sum(float(np.vdot(part, part)) for part in parts)))


class MetaPlasticity:
    """Use each real transition once, retaining a bounded, shape-compatible recent window.

    ``hyper`` learns a scalar rate. ``gate`` learns a three-feature logistic gate.
    Both use delayed directional feedback: the next real transition's gradient is
    compared with the descent direction chosen on the prior observation.
    """

    WINDOW = 32
    RATE_MIN = 1e-6
    RATE_MAX = 0.01

    def __init__(self, model, method, seed, *, rate=None):
        if method not in META_METHODS:
            raise ValueError(f"Unknown meta-plasticity method: {method}")
        self.model, self.method = model, method
        self.rng = np.random.default_rng(seed)
        self.rate = 0.001 if rate is None else float(rate)
        if not np.isfinite(self.rate) or not self.RATE_MIN <= self.rate <= self.RATE_MAX:
            raise ValueError(f"rate must be finite and in [{self.RATE_MIN}, {self.RATE_MAX}]")
        self.mean = [np.zeros_like(w) for w in model.weights]
        self.square = [np.zeros_like(w) for w in model.weights]
        self.steps = 0
        self.rows = []
        self.seen = 0
        self.theta = np.array([0.0, 0.0, 0.0])
        self.meta_rate = 0.02
        self.pending = None
        self.last_feedback = 0.0
        self.last_gate = 1.0

    @property
    def stats(self):
        return {
            "rate": self.rate,
            "gate": self.last_gate,
            "feedback": self.last_feedback,
            "meta_parameters": self.theta.copy(),
            "steps": self.steps,
        }

    @staticmethod
    def _shape(row):
        return tuple(part.shape for part in row)

    def _direction(self, gradients):
        """Advance Adam state and return its finite, bias-corrected descent direction."""
        self.steps += 1
        result = []
        for mean, square, grad in zip(self.mean, self.square, gradients, strict=True):
            mean *= 0.9
            mean += 0.1 * grad
            square *= 0.999
            square += 0.001 * grad**2
            result.append((mean / (1 - 0.9**self.steps)) / (np.sqrt(square / (1 - 0.999**self.steps)) + 1e-8))
        return result

    def _apply(self, direction, rate):
        for weight, step in zip(self.model.weights, direction, strict=True):
            weight -= rate * step

    def observe(self, past, action, change):
        past, action, change = (np.asarray(x, dtype=float) for x in (past, action, change))
        if past.ndim not in (1, 2) or action.ndim != 1 or change.ndim != 1 or not action.size or not change.size:
            raise ValueError("past must be a vector or frame; action and change must be nonempty vectors")
        if not all(np.isfinite(x).all() for x in (past, action, change)):
            raise ValueError("transition values must be finite")
        row = (past.copy(), action.copy(), change.copy())
        self.seen += 1

        # Delayed feedback is evaluated on only the newly arrived transition, which
        # was not part of the batch that selected the stored prior direction.
        if self.pending is not None:
            loss, current_grad = self.model.loss_and_gradients(past[None, ...], action[None, ...], change[None, ...])
            old_direction, old_features, old_gate = self.pending
            denom = max(_norm(current_grad) * _norm(old_direction), 1e-12)
            alignment = float(np.clip(_dot(current_grad, old_direction) / denom, -1.0, 1.0))
            self.last_feedback = alignment
            if self.method == "hyper":
                # Positive alignment says the prior descent direction also reduces
                # this unseen loss. Adapt log(rate) with a clipped scalar signal.
                self.rate = float(np.clip(self.rate * np.exp(0.08 * alignment), self.RATE_MIN, self.RATE_MAX))
            else:
                x = old_features
                self.theta += self.meta_rate * alignment * old_gate * (1 - old_gate) * x
                self.theta = np.clip(self.theta, -8.0, 8.0)

        if len(self.rows) == self.WINDOW:
            self.rows.pop(0)
        self.rows.append(row)
        key = self._shape(row)
        batch = [item for item in self.rows if self._shape(item) == key]
        past_batch, action_batch, change_batch = (np.stack([item[i] for item in batch]) for i in range(3))
        loss, gradients = self.model.loss_and_gradients(past_batch, action_batch, change_batch)
        direction = self._direction(gradients)
        if self.method == "hyper":
            gate, features = 1.0, np.zeros(3)
        else:
            features = np.array([1.0, np.tanh(float(loss)), self.last_feedback])
            z = float(np.clip(self.theta @ features, -20, 20))
            gate = float(1 / (1 + np.exp(-z)))
        self.last_gate = gate
        self._apply(direction, self.rate * gate)
        self.pending = (direction, features, gate)
