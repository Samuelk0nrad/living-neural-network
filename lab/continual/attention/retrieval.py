"""Action-conditioned cross-attention inside the shared motion predictor.

A single query retrieves previous responses for each proposed command.
Each key combines the same relative lags on each motor. Values stay
separate per sensor. No parameter is indexed by a wire identity.
"""

import numpy as np

from .. import context_learning, rank_training
from ..ports import PortPredictor

LOCAL = 8
LAGS = 4
HEADS = 4


def windows(x):
    """(examples, time, wires, lags), from oldest lag to most recent."""
    left = np.zeros((len(x), LAGS - 1, x.shape[-1]))
    sequence = np.concatenate((left, x), axis=1)
    return np.lib.stride_tricks.sliding_window_view(sequence, LAGS, axis=1)


def unroll(grad):
    """Adjoint of left-padded sliding windows. Ignore gradients into padding."""
    output = grad[..., -1].copy()
    for lag in range(1, LAGS):
        output[:, :-lag] += grad[:, lag:, :, -1 - lag]
    return output


def normalize(scores, valid, mode):
    mask = valid[:, None, :]
    if mode == "signed":
        scale = np.sqrt(np.maximum(1, mask.sum(axis=-1, keepdims=True)))
        return np.tanh(scores) * mask / scale
    if mode != "attention":
        raise ValueError("Unknown temporal match")
    # Ignore left padding, even when every key is missing on the first step.
    logits = np.where(mask, scores, -np.inf)
    largest = np.max(logits, axis=-1, keepdims=True)
    raw = np.exp(logits - np.where(np.isfinite(largest), largest, 0))
    return raw / np.maximum(1, raw.sum(axis=-1, keepdims=True))


def adjoint(gradient, attention, valid, mode):
    if mode == "signed":
        mask = valid[:, None, :]
        count = np.maximum(1, mask.sum(axis=-1, keepdims=True))
        return gradient * mask * (1 - count * attention**2) / np.sqrt(count)
    return attention * (gradient - (gradient * attention).sum(axis=-1, keepdims=True))


class ReadHistory(PortPredictor):
    def __init__(self, base, seed, history, size, mode):
        if history < LOCAL or base.history != LOCAL or size <= 0 or size % HEADS:
            raise ValueError("Expected at least eight past commands and equally sized heads")
        self.history, self.width, self.mode = history, base.width, mode
        self.local = base
        self.head_size = size // HEADS
        rng = np.random.default_rng([seed, 7304])
        self.projections = [
            rng.normal(0, LAGS**-0.5, (LAGS, size)),
            rng.normal(0, LAGS**-0.5, (HEADS, LAGS, self.head_size)),
            rng.normal(0, LAGS**-0.5, (HEADS, LAGS, self.head_size)),
            rng.normal(0, 0.3 / np.sqrt(size), (size, self.width)),
        ]
        self.weights = self.local.weights + self.projections

    def _forward(self, past, actions, *, valid=None):
        wq, wk, wv, wo = self.projections
        b, t, wires = past.shape
        a, m = actions.shape
        s = wires - m
        if valid is None:
            valid = np.ones((b, t))
        else:
            valid = np.broadcast_to(valid, (b, t))
            past = np.where(valid[..., None], past, 0)
        # When scoring all proposed commands, project each proposal and share
        # a single copy of the full history. Training uses one history per row.
        keys = windows(past[:, :, :m]).reshape(b, t, m * LAGS)
        values = windows(past[:, :, m:]).reshape(b, t, s * LAGS)
        recent = np.broadcast_to(past[:, 1 - LAGS :, :m].swapaxes(1, 2), (a, m, LAGS - 1))
        commands = np.concatenate((recent, actions[..., None]), axis=-1)
        query = np.tanh(commands @ wq).reshape(a, m, HEADS, self.head_size).swapaxes(1, 2)
        # Fold the key projection into the query, so the dot product never
        # materializes a time × motors × heads × features tensor.
        filters = (query @ wk.swapaxes(1, 2)).reshape(a, HEADS, -1) / np.sqrt(m * self.head_size)
        scores = filters @ keys.swapaxes(1, 2)
        attention = normalize(scores, valid, self.mode)
        pooled = (attention @ values).reshape(a, HEADS, s, LAGS)
        read = np.tanh(pooled @ wv).swapaxes(1, 2).reshape(a, s, -1)
        prediction, cache = self.local._forward(past[:, -LOCAL:], actions, extra=read @ wo)
        return prediction, (cache, valid, keys, values, commands, query, filters, attention, pooled, read)

    def _backward(self, cache, grad, *, with_history=False):
        local, valid, keys, values, commands, query, filters, attention, pooled, read = cache
        wq, wk, wv, wo = self.projections
        n, m = commands.shape[:2]
        s = grad.shape[1]
        if len(keys) != n:
            raise ValueError("Training needs one history per command")
        main = self.local._backward(local, grad, with_history=with_history)
        if with_history:
            main, local_history = main
        hidden = local[-1]
        drive = grad[..., None] * self.local.weights[-2] * (1 - hidden**2)
        d_out = read.reshape(n * s, -1).T @ drive.reshape(n * s, -1)
        d_read = (drive @ wo.T) * (1 - read**2)
        d_value = d_read.reshape(n, s, HEADS, self.head_size).swapaxes(1, 2)
        d_wv = (pooled.swapaxes(2, 3) @ d_value).sum(axis=0)
        d_pool = (d_value @ wv.swapaxes(1, 2)).reshape(n, HEADS, -1)
        d_scores = adjoint(d_pool @ values.swapaxes(1, 2), attention, valid, self.mode)
        d_filters = (d_scores @ keys).reshape(n, HEADS, m, LAGS) / np.sqrt(m * self.head_size)
        d_wk = (d_filters.swapaxes(2, 3) @ query).sum(axis=0)
        d_query = (d_filters @ wk) * (1 - query**2)
        d_pre = d_query.swapaxes(1, 2).reshape(n * m, -1)
        d_wq = commands.reshape(n * m, LAGS).T @ d_pre
        weights = main + [d_wq, d_wk, d_wv, d_out]
        if not with_history:
            return weights
        # A later forecast can teach the first one through the retrieved
        # response as well as through the original eight-step projection.
        d_keys = (d_scores.swapaxes(1, 2) @ filters).reshape(n, self.history, m, LAGS)
        d_values = (attention.swapaxes(1, 2) @ d_pool).reshape(n, self.history, s, LAGS)
        history = unroll(np.concatenate((d_keys, d_values), axis=2))
        d_recent = (d_pre @ wq.T).reshape(n, m, LAGS)
        history[:, 1 - LAGS :, :m] += d_recent[:, :, :-1].swapaxes(1, 2)
        history[:, -LOCAL:] += local_history
        return weights, history * valid[..., None]


class Predictor(context_learning.CalibratedProbe):
    """The original reward estimator sees just eight outcomes, even for long motion histories."""

    def __init__(self, seed, width=48, history=8, size=0, mode="original"):
        super().__init__(seed, "full-slope", history=LOCAL, width=width)
        if mode == "original":
            if size or history != LOCAL:
                raise ValueError("The reference has no extra context")
        elif mode in ("attention", "signed"):
            self.history = history
            self.dynamics = ReadHistory(self.dynamics, seed, history, size, mode)
            self.weights = self.dynamics.weights + self.readout + self.importance
        else:
            raise ValueError("Expected a known motion predictor")

    def _gain(self, past, sensors):
        return super()._gain(past[..., -LOCAL:, :], sensors)


class Objective(rank_training.RankLoss):
    """Only the motion predictor gets the longer history."""

    def _endpoint_loss(self, past, now, memory, prediction, delta, reward):
        return super()._endpoint_loss(past[:, -LOCAL:], now, memory[:, -LOCAL:], prediction, delta, reward)
