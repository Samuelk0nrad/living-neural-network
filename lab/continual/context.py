"""Adapt the shared reward readout to recent evidence, differentiating through the fit."""

import numpy as np

from ..transfer.model import SCALE
from .core import advance
from .value import ValueAgent, ValuePredictor, pack
from .value import examples as base_examples


def with_memory(packed, memory):
    """Align the past reward labels with the history. Leave the query row empty."""
    pad = np.zeros((*memory.shape[:-2], 1, memory.shape[-1]))
    return np.concatenate((packed, np.concatenate((memory, pad), axis=-2)), axis=-1)


def examples(observations, actions, rewards, history):
    """The query at t can use at most the H outcomes ending at t-1."""
    packed, command, target = base_examples(observations, actions, rewards, history)
    outcomes = np.concatenate((observations[:, 1:], rewards[..., None], np.ones((*rewards.shape, 1))), axis=-1)
    padded = np.pad(outcomes[:, :-1], ((0, 0), (history, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, history, axis=1)
    memory = windows.swapaxes(-1, -2).reshape(len(command), history, -1)
    return with_memory(packed, memory), command, target


class ContextPredictor(ValuePredictor):
    """The absolute readout with temporary ridge regression in its learned feature space."""

    def __init__(self, seed, *, history=8, width=48, features=24, penalty=0.01):
        super().__init__(seed, history=history, width=width, features=features)
        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError("A positive ridge penalty is required")
        self.penalty = penalty

    def _fit(self, memory):
        # Flattening preserves identity *within* the short context. Inner products
        # are invariant if every reading in the window is permuted identically.
        x, rewards, valid = memory[..., :-2], memory[..., -2], memory[..., -1]
        slope, bias, out, intercept = self.readout
        hidden = np.tanh(x[..., None] * slope + bias)
        pooled = hidden.sum(axis=2) / np.sqrt(x.shape[-1])
        base = np.tanh(pooled @ out + intercept)
        flat = hidden.reshape(*x.shape[:2], -1)
        features = flat / np.sqrt(flat.shape[-1]) * valid[..., None]
        kernel = features @ features.swapaxes(1, 2) + valid[..., None] * valid[:, None]
        kernel += self.penalty * np.eye(self.history)
        error = (rewards - base) * valid
        alpha = np.linalg.solve(kernel, error[..., None])[..., 0]
        return features, alpha, (x, valid, hidden, pooled, base, kernel)

    def adjust(self, memory):
        """One temporary linear correction for all plans from this real history."""
        features, alpha, _ = self._fit(memory[None])
        return alpha[0] @ features[0], float(alpha[0] @ memory[:, -1])

    def score(self, readings, adjustment):
        value, (hidden, _) = self._value(readings, None)
        flat = hidden.reshape(len(value), -1)
        weights, bias = adjustment
        return value + (flat @ weights) / np.sqrt(flat.shape[1]) + bias

    def loss_and_gradients(self, packed, actions, target):
        motors = actions.shape[1]
        delta, reward = target[:, :-1], target[:, -1]
        sensors = delta.shape[1]
        split = motors + sensors
        past, now = packed[:, :-1, :split], packed[:, -1, motors:split]
        memory = packed[:, :-1, split:]
        if past.shape[1] != self.history or memory.shape[-1] != sensors + 2:
            raise ValueError("Expected one reading and one reward record per past outcome")
        prediction, cache = self.dynamics._forward(past, actions)
        readings = now + SCALE * prediction
        value, (hidden, pooled) = self._value(readings, None)
        features, alpha, saved = self._fit(memory)
        x, valid, old_hidden, old_pooled, base, kernel = saved
        flat = hidden.reshape(len(readings), -1)
        scale = np.sqrt(flat.shape[1])
        query = flat / scale
        similarities = (features @ query[..., None])[..., 0] + valid
        error = value + np.sum(similarities * alpha, axis=1) - reward
        residual = prediction - delta / SCALE
        norm = np.hypot(1, residual)
        loss = np.mean(norm - 1) + 0.5 * np.mean(error**2)

        # d(K^-1 e) = K^-1 (de - dK alpha). The adjoint solve trains
        # the embedding of the earlier readings as well as today's query.
        adjoint = np.linalg.solve(kernel, similarities[..., None])[..., 0]
        g = error / len(readings)
        g_now = g * (1 - value**2)
        g_past = -g[:, None] * adjoint * valid * (1 - base**2)
        slope, _, out, _ = self.readout
        updated = (alpha[:, None] @ features)[:, 0]
        projected = (adjoint[:, None] @ features)[:, 0]
        grad_features = alpha[..., None] * (query - projected)[:, None] - adjoint[..., None] * updated[:, None]
        grad_features *= (valid * g[:, None] / scale)[..., None]
        recent = g_past[..., None, None] * out / np.sqrt(sensors) + grad_features.reshape(old_hidden.shape)
        recent *= 1 - old_hidden**2
        current = g_now[:, None, None] * out / np.sqrt(sensors)
        current = (current + (g[:, None] * updated / scale).reshape(hidden.shape)) * (1 - hidden**2)
        gradients = [
            (current * readings[..., None]).sum(axis=(0, 1)) + (recent * x[..., None]).sum(axis=(0, 1, 2)),
            current.sum(axis=(0, 1)) + recent.sum(axis=(0, 1, 2)),
            pooled.T @ g_now + old_pooled.reshape(-1, len(out)).T @ g_past.ravel(),
            np.array([g_now.sum() + g_past.sum()]),
        ]
        grad = residual / (norm * residual.size) + SCALE * (current @ slope)
        return float(loss), self.dynamics._backward(cache, grad) + gradients


class ContextAgent(ValueAgent):
    def connect(self, sensors, motors):
        if self.shape != (sensors - 1, motors):
            self.memory = np.zeros((self.model.history, sensors + 1))
        super().connect(sensors, motors)

    def choose(self, observation, candidates, *, horizon, reward=True):
        past, readings = self.past, observation[:-1]
        adjustment = self.model.adjust(self.memory)
        scores = np.zeros(len(candidates))
        for t in range(horizon):
            delta = self.model.dynamics.predict(past, candidates)
            readings = readings + delta
            scores += self.model.score(readings, adjustment)
            if t + 1 < horizon:
                past = advance(past, candidates, delta)
        return candidates[np.argmax(scores)].copy()

    def observe(self, action, change, *, before):
        after = change + before
        target = change.copy()
        target[-1] = after[-1]
        self.learning.observe(with_memory(pack(self.past, before[:-1]), self.memory), action, target)
        self.past = advance(self.past, action, change[:-1])
        self.memory[:-1] = self.memory[1:]
        self.memory[-1, :-1] = after
        self.memory[-1, -1] = 1
