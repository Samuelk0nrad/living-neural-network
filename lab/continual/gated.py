"""A 3,750-parameter GRU predictor for the round-5 recurrent comparison."""

from __future__ import annotations

import numpy as np

from ..transfer.model import SCALE
from .recurrent import RecurrentAgent, rmse
from .recurrent import fit as fit_sequence

__all__ = ["GatedModel", "RecurrentAgent", "fit", "rmse"]


def _sigmoid(value):
    return 1 / (1 + np.exp(-np.clip(value, -30, 30)))


def cell_weights(rng, inputs, width):
    """Update, reset and candidate matrices for one gated recurrent unit."""
    weights = []
    for _ in range(3):
        weights.extend(
            [
                rng.normal(0, 0.35, (inputs, width)),
                rng.normal(0, 0.35 / np.sqrt(width), (width, width)),
                np.zeros(width),
            ]
        )
    return weights


def cell_step(weights, hidden, x):
    wz, uz, bz, wr, ur, br, wn, un, bn = weights[:9]
    z = _sigmoid(x @ wz + hidden @ uz + bz)
    r = _sigmoid(x @ wr + hidden @ ur + br)
    candidate = np.tanh(x @ wn + (r * hidden) @ un + bn)
    new = z * hidden + (1 - z) * candidate
    return new, (x, z, r, candidate, new)


def cell_backward(weights, grads, hprev, saved, future, *, with_input=False):
    """Accumulate the weight gradients and return the gradient on the entering state."""
    x, z, r, candidate, _ = saved
    dn = future * (1 - z)
    dz = future * (hprev - candidate)
    cand_pre = dn * (1 - candidate**2)
    z_pre = dz * z * (1 - z)
    drh = cand_pre @ weights[7].T
    r_pre = drh * hprev * r * (1 - r)
    for gate, grad in ((0, z_pre), (3, r_pre), (6, cand_pre)):
        recurrent_input = r * hprev if gate == 6 else hprev
        grads[gate] += x.T @ grad
        grads[gate + 1] += recurrent_input.T @ grad
        grads[gate + 2] += grad.sum(0)
    previous = future * z + z_pre @ weights[1].T + r_pre @ weights[4].T
    previous += drh * r
    if with_input:
        # A predicted input can also receive supervision from later steps.
        return previous, z_pre @ weights[0].T + r_pre @ weights[3].T + cand_pre @ weights[6].T
    return previous


class GatedModel:
    """GRU state update with the recurrent predictor's action-affine readout."""

    def __init__(self, seed: int, width: int = 32):
        rng = np.random.default_rng(seed)
        self.width = width
        self.weights = cell_weights(rng, 4, width)
        self.weights.extend([rng.normal(0, 0.1 / np.sqrt(width), (width, 6)), np.zeros(6)])

    def step(self, hidden, action):
        response = (hidden @ self.weights[9] + self.weights[10]).reshape(-1, 3, 2)
        return SCALE * (response[:, 0] + np.einsum("bi,bij->bj", action, response[:, 1:]))

    def update_state(self, hidden, action, change):
        x = np.concatenate((action, np.clip(change / SCALE, -4, 4)), axis=-1)
        return cell_step(self.weights, hidden, x)[0]

    def predict_sequence(self, actions, changes, initial_hidden=None):
        n, steps, _ = actions.shape
        h = np.zeros((n, self.width)) if initial_hidden is None else np.asarray(initial_hidden).copy()
        preds, pres, caches = [], [], []
        for t in range(steps):
            pre = h
            response = (pre @ self.weights[9] + self.weights[10]).reshape(n, 3, 2)
            preds.append(SCALE * (response[:, 0] + np.einsum("bi,bij->bj", actions[:, t], response[:, 1:])))
            x = np.concatenate((actions[:, t], np.clip(changes[:, t] / SCALE, -4, 4)), axis=1)
            h, saved = cell_step(self.weights, pre, x)
            pres.append(pre)
            caches.append(saved)
        return np.stack(preds, 1), np.stack(pres, 1), caches

    def loss_and_gradients(self, actions, delta, initial_hidden=None):
        pred, pre, caches = self.predict_sequence(actions, delta, initial_hidden)
        err = pred / SCALE - delta / SCALE
        norm = np.sqrt(1 + err**2)
        d = err / (norm * err.size)
        n, steps, _ = actions.shape
        query = np.concatenate((np.ones((n, steps, 1)), actions), axis=-1)
        gout = (query[..., :, None] * d[..., None, :]).reshape(-1, 6)
        grads = [np.zeros_like(w) for w in self.weights]
        grads[9] = pre.reshape(-1, self.width).T @ gout
        grads[10] = gout.sum(0)
        future = np.zeros((n, self.width))
        for t in range(steps - 1, -1, -1):
            future = cell_backward(self.weights, grads, pre[:, t], caches[t], future)
            future += gout.reshape(n, steps, 6)[:, t] @ self.weights[9].T
        return float(np.mean(norm - 1)), grads


def fit(observations, actions, seed: int, *, epochs=6, width=32):
    return fit_sequence(observations, actions, seed, epochs=epochs, width=width, factory=GatedModel)
