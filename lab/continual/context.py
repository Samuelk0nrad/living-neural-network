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

    def __init__(self, seed, *, history=8, width=48, features=24, penalty=0.01, weighted=False):
        super().__init__(seed, history=history, width=width, features=features)
        if not np.isfinite(penalty) or penalty <= 0:
            raise ValueError("A positive ridge penalty is required")
        self.penalty = penalty
        self.reward_window = history
        self.weighted = weighted
        if weighted:
            rng = np.random.default_rng([seed, 706])
            self.importance = [
                rng.normal(0, 1 / np.sqrt(history), (history, features)),
                rng.normal(0, 0.5, features),
                np.zeros(features),
            ]
            self.weights.extend(self.importance)

    def _gain_values(self, logits):
        return 1 + np.tanh(logits)

    def _gain_backward(self, gain, dg):
        return dg * (1 - (gain - 1) ** 2)

    def _gain(self, past, sensors):
        if not self.weighted:
            return 1.0, None
        w, b, out = self.importance
        motion = past[..., -sensors:].swapaxes(-2, -1)
        hidden = np.tanh(motion @ w + b)
        gain = self._gain_values(hidden @ out)
        return gain[..., None], (motion, hidden)

    def _features(self, x, gain):
        slope, bias, out, intercept = self.readout
        hidden = np.tanh(x[..., None] * slope + bias)
        scaled = hidden * gain
        pooled = scaled.sum(axis=-2) / np.sqrt(x.shape[-1])
        return np.tanh(pooled @ out + intercept), hidden, scaled, pooled

    def _fit(self, memory, gain):
        # Flattening preserves identity *within* the short context. Inner products
        # are invariant if every reading in the window is permuted identically.
        x, rewards, valid = memory[..., :-2], memory[..., -2], memory[..., -1]
        base, hidden, scaled, pooled = self._features(x, gain)
        flat = scaled.reshape(*x.shape[:2], -1)
        features = flat / np.sqrt(flat.shape[-1]) * valid[..., None]
        kernel = features @ features.swapaxes(1, 2) + valid[..., None] * valid[:, None]
        kernel += self.penalty * np.eye(memory.shape[1])
        error = (rewards - base) * valid
        alpha = np.linalg.solve(kernel, error[..., None])[..., 0]
        return features, alpha, (x, valid, hidden, pooled, base, kernel)

    def adjust(self, memory, past=None):
        """One temporary linear correction for all plans from this real history."""
        gain, _ = self._gain(past, memory.shape[-1] - 2)
        features, alpha, _ = self._fit(memory[None], gain)
        return alpha[0] @ features[0], float(alpha[0] @ memory[:, -1]), gain

    def score(self, readings, adjustment):
        weights, bias, gain = adjustment
        value, _, scaled, _ = self._features(readings, gain)
        flat = scaled.reshape(len(value), -1)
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
        loss, grad, gradients = self._endpoint_loss(past, now, memory, prediction, delta, reward)
        return loss, self.dynamics._backward(cache, grad) + gradients

    def _endpoint_loss(self, past, now, memory, prediction, delta, reward):
        """Score a normalized displacement and return its gradient plus the readout gradients."""
        sensors = delta.shape[1]
        readings = now + SCALE * prediction
        gain, trace = self._gain(past, sensors)
        old_gain = gain[:, None] if self.weighted else 1.0
        value, hidden, scaled, pooled = self._features(readings, gain)
        features, alpha, saved = self._fit(memory, old_gain)
        x, valid, old_hidden, old_pooled, base, kernel = saved
        flat = scaled.reshape(len(readings), -1)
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
        current = g_now[:, None, None] * out / np.sqrt(sensors)
        current = current + (g[:, None] * updated / scale).reshape(hidden.shape)
        if self.weighted:
            # A *single* gain for a sensor affects all its measured and proposed
            # readings. Both paths train it, without a channel supervision signal.
            dg = (current * hidden).sum(axis=-1) + (recent * old_hidden).sum(axis=(1, 3))
        recent *= old_gain * (1 - old_hidden**2)
        current *= gain * (1 - hidden**2)
        gradients = [
            (current * readings[..., None]).sum(axis=(0, 1)) + (recent * x[..., None]).sum(axis=(0, 1, 2)),
            current.sum(axis=(0, 1)) + recent.sum(axis=(0, 1, 2)),
            pooled.T @ g_now + old_pooled.reshape(-1, len(out)).T @ g_past.ravel(),
            np.array([g_now.sum() + g_past.sum()]),
        ]
        if self.weighted:
            motion, h = trace
            dz = self._gain_backward(gain[..., 0], dg)
            dx = dz[..., None] * self.importance[2] * (1 - h**2)
            gradients.extend(
                [
                    motion.reshape(-1, motion.shape[-1]).T @ dx.reshape(-1, dx.shape[-1]),
                    dx.sum(axis=(0, 1)),
                    (h * dz[..., None]).sum(axis=(0, 1)),
                ]
            )
        grad = residual / (norm * residual.size) + SCALE * (current @ slope)
        return float(loss), grad, gradients


class ContextAgent(ValueAgent):
    def connect(self, sensors, motors):
        if self.shape != (sensors - 1, motors):
            # Keep full training rows even when the temporary fit uses fewer.
            window = self.model.reward_window
            if type(window) is not int or window < 1:
                raise ValueError("A reward window must contain a positive number of outcomes")
            self.memory = np.zeros((max(self.model.history, window), sensors + 1))
        super().connect(sensors, motors)

    def forecasts(self, observation, candidates, *, horizon):
        """Use the same real evidence for every imagined decision in the plan."""
        past, readings = self.past, observation[:-1]
        adjustment = self.model.adjust(self.memory[-self.model.reward_window :], self.past)
        valid = self.memory[-self.model.history :, -1]
        scores = np.empty((len(candidates), horizon))
        for t in range(horizon):
            delta = self.model.dynamics.predict(past, candidates, valid=valid)
            readings = readings + delta
            scores[:, t] = self.model.score(readings, adjustment)
            if t + 1 < horizon:
                past = advance(past, candidates, delta)
                valid = np.append(valid[1:], 1.0)
        return scores

    def observe(self, action, change, *, before):
        after = change + before
        target = change.copy()
        target[-1] = after[-1]
        recent = self.memory[-self.model.history :]
        self.learning.observe(with_memory(pack(self.past, before[:-1]), recent), action, target)
        self.past = advance(self.past, action, change[:-1])
        self.memory[:-1] = self.memory[1:]
        self.memory[-1, :-1] = after
        self.memory[-1, -1] = 1
