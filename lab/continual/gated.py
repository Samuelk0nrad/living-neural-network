"""A 3,750-parameter GRU predictor for the round-5 recurrent comparison."""

from __future__ import annotations

import numpy as np

from ..transfer.model import SCALE
from .recurrent import RecurrentAgent, rmse
from .recurrent import fit as fit_sequence

__all__ = ["GatedModel", "RecurrentAgent", "fit", "rmse"]


def _sigmoid(value):
    return 1 / (1 + np.exp(-np.clip(value, -30, 30)))


class GatedModel:
    """GRU state update with the recurrent predictor's action-affine readout."""

    def __init__(self, seed: int, width: int = 32):
        rng = np.random.default_rng(seed)
        self.width = width
        self.weights = []
        for _ in range(3):
            self.weights.extend(
                [
                    rng.normal(0, 0.35, (4, width)),
                    rng.normal(0, 0.35 / np.sqrt(width), (width, width)),
                    np.zeros(width),
                ]
            )
        self.weights.extend([rng.normal(0, 0.1 / np.sqrt(width), (width, 6)), np.zeros(6)])

    def step(self, hidden, action):
        response = (hidden @ self.weights[9] + self.weights[10]).reshape(-1, 3, 2)
        return SCALE * (response[:, 0] + np.einsum("bi,bij->bj", action, response[:, 1:]))

    def update_state(self, hidden, action, change):
        x = np.concatenate((action, np.clip(change / SCALE, -4, 4)), axis=-1)
        wz, uz, bz, wr, ur, br, wn, un, bn = self.weights[:9]
        z = _sigmoid(x @ wz + hidden @ uz + bz)
        r = _sigmoid(x @ wr + hidden @ ur + br)
        candidate = np.tanh(x @ wn + (r * hidden) @ un + bn)
        return z * hidden + (1 - z) * candidate

    def predict_sequence(self, actions, changes, initial_hidden=None):
        n, steps, _ = actions.shape
        h = np.zeros((n, self.width)) if initial_hidden is None else np.asarray(initial_hidden).copy()
        preds, pres, caches = [], [], []
        for t in range(steps):
            pre = h
            response = (pre @ self.weights[9] + self.weights[10]).reshape(n, 3, 2)
            preds.append(SCALE * (response[:, 0] + np.einsum("bi,bij->bj", actions[:, t], response[:, 1:])))
            x = np.concatenate((actions[:, t], np.clip(changes[:, t] / SCALE, -4, 4)), axis=1)
            wz, uz, bz, wr, ur, br, wn, un, bn = self.weights[:9]
            z = _sigmoid(x @ wz + pre @ uz + bz)
            r = _sigmoid(x @ wr + pre @ ur + br)
            candidate = np.tanh(x @ wn + (r * pre) @ un + bn)
            h = z * pre + (1 - z) * candidate
            pres.append(pre)
            caches.append((x, z, r, candidate, h))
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
            x, z, r, candidate, _ = caches[t]
            hprev = pre[:, t]
            dn = future * (1 - z)
            dz = future * (hprev - candidate)
            cand_pre = dn * (1 - candidate**2)
            z_pre = dz * z * (1 - z)
            un = self.weights[7]
            drh = cand_pre @ un.T
            r_pre = drh * hprev * r * (1 - r)
            direct_prev = future * z
            for gate, grad in ((0, z_pre), (3, r_pre), (6, cand_pre)):
                recurrent_input = r * hprev if gate == 6 else hprev
                grads[gate] += x.T @ grad
                grads[gate + 1] += recurrent_input.T @ grad
                grads[gate + 2] += grad.sum(0)
            future = direct_prev + z_pre @ self.weights[1].T + r_pre @ self.weights[4].T
            future += drh * r
            future += gout.reshape(n, steps, 6)[:, t] @ self.weights[9].T
        return float(np.mean(norm - 1)), grads


def fit(observations, actions, seed: int, *, epochs=6, width=32):
    return fit_sequence(observations, actions, seed, epochs=epochs, width=width, factory=GatedModel)
