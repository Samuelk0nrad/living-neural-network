"""A persistently stateful recurrent predictor for round-5 comparisons."""

from __future__ import annotations

import numpy as np

from ..transfer.model import SCALE
from .plasticity import GradientAdam


class RecurrentModel:
    def __init__(self, seed: int, width: int = 32):
        rng = np.random.default_rng(seed)
        self.width = width
        self.weights = [
            rng.normal(0, 0.35, (4, width)),
            rng.normal(0, 0.35 / np.sqrt(width), (width, width)),
            np.zeros(width),
            rng.normal(0, 0.1 / np.sqrt(width), (width, 6)),
            np.zeros(6),
        ]

    def step(self, hidden, action):
        _, _, _, out, offset = self.weights
        # Hidden is already the state before this command. Predict affine action effects.
        response = (hidden @ out + offset).reshape(-1, 3, 2)
        change = SCALE * (response[:, 0] + np.einsum("bi,bij->bj", action, response[:, 1:]))
        return change

    def update_state(self, hidden, action, change):
        wx, wh, bias, _, _ = self.weights
        x = np.concatenate((action, np.clip(change / SCALE, -4, 4)), axis=-1)
        return np.tanh(x @ wx + hidden @ wh + bias)

    def predict_sequence(self, actions, changes, initial_hidden=None):
        """Predict aligned transitions from zero episode state; used in training/evaluation."""
        wx, wh, bias, out, offset = self.weights
        n, steps, _ = actions.shape
        h = np.zeros((n, self.width)) if initial_hidden is None else np.asarray(initial_hidden).copy()
        pred, states, pre = [], [], []
        for t in range(steps):
            pre.append(h)
            r = (h @ out + offset).reshape(n, 3, 2)
            pred.append(SCALE * (r[:, 0] + np.einsum("bi,bij->bj", actions[:, t], r[:, 1:])))
            states.append(
                np.tanh(
                    np.concatenate((actions[:, t], np.clip(changes[:, t] / SCALE, -4, 4)), axis=1) @ wx + h @ wh + bias
                )
            )
            h = states[-1]
        return np.stack(pred, 1), np.stack(pre, 1), np.stack(states, 1)

    def loss_and_gradients(self, actions, delta, initial_hidden=None):
        pred, pre, states = self.predict_sequence(actions, delta, initial_hidden)
        # Smooth robust error, scaled target delta as in the round-4 predictor.
        err = pred / SCALE - delta / SCALE
        denom = np.sqrt(1 + err**2)
        d = err / (denom * err.size)
        n, steps, _ = actions.shape
        query = np.concatenate((np.ones((n, steps, 1)), actions), axis=-1)
        gout = (query[..., :, None] * d[..., None, :]).reshape(-1, 6)
        flat = pre.reshape(-1, self.width)
        grads = [np.zeros_like(w) for w in self.weights]
        grads[3] = flat.T @ gout
        grads[4] = gout.sum(0)
        dhnext = np.zeros((n, self.width))
        _, wh, _ = self.weights[:3]
        for t in range(steps - 1, -1, -1):
            da = dhnext * (1 - states[:, t] ** 2)
            x = np.concatenate((actions[:, t], np.clip(delta[:, t] / SCALE, -4, 4)), axis=1)
            grads[0] += x.T @ da
            grads[1] += pre[:, t].T @ da
            grads[2] += da.sum(0)
            dhnext = gout.reshape(n, steps, 6)[:, t] @ self.weights[3].T + da @ wh.T
        return float(np.mean(denom - 1)), grads


def fit(observations, actions, seed: int, *, epochs=6, width=32, factory=RecurrentModel):
    obs, actions = np.asarray(observations), np.asarray(actions)
    if (
        obs.ndim != 3
        or actions.ndim != 3
        or obs.shape[:2] != (actions.shape[0], actions.shape[1] + 1)
        or obs.shape[2] != 2
        or actions.shape[2] != 2
    ):
        raise ValueError("expected observations (episodes, steps+1, 2), actions (episodes, steps, 2)")
    if epochs < 1 or width < 1:
        raise ValueError("epochs and width must be positive")
    delta = np.diff(obs, axis=1)
    model = factory(seed, width)
    rng = np.random.default_rng([seed, 5])
    opt = GradientAdam(model, 0.002)
    model.fit_losses = []
    for _ in range(epochs):
        order = rng.permutation(len(obs))
        epoch_losses = []
        for start in range(0, len(order), 32):
            ids = order[start : start + 32]
            loss, grad = model.loss_and_gradients(actions[ids], delta[ids])
            epoch_losses.append(loss)
            opt.step(grad)
        model.fit_losses.append(float(np.mean(epoch_losses)))
    return model


class RecurrentAgent:
    def __init__(self, model, method: str, seed: int, *, rate=None):
        if method not in ("frozen", "online", "slow"):
            raise ValueError("method must be frozen, online or slow")
        self.model, self.method = model, method
        self.hidden = np.zeros((1, model.width))
        self.rate = rate if rate is not None else (0.0001 if method == "slow" else 0.001)
        self.opt = None if method == "frozen" else GradientAdam(model, self.rate)
        self.rows = []

    def connect(self, sensors, motors):
        if (sensors, motors) != (2, 2):
            raise ValueError("recurrent comparison requires 2 sensors and 2 motors")

    def choose(self, observation, candidates, *, horizon, reward=False):
        candidates = np.asarray(candidates)
        h = np.broadcast_to(self.hidden, (len(candidates), self.model.width)).copy()
        total = np.zeros((len(candidates), 2))
        for _ in range(horizon):
            change = self.model.step(h, candidates)
            total += change
            h = self.model.update_state(h, candidates, change)
        if reward:
            raise ValueError("This comparator receives only two offset channels")
        score = -np.sum((observation + total) ** 2, axis=1)
        return candidates[np.argmax(score)].copy()

    def observe(self, action, change):
        a, d = np.asarray(action)[None, :], np.asarray(change)[None, :]
        pre = self.hidden.copy()
        if self.method != "frozen":
            self.rows.append((pre[0].copy(), a[0].copy(), d[0].copy()))
            self.rows = self.rows[-16:]
            # Bounded BPTT over only actual transitions. Recompute from the measured
            # hidden state at the oldest row; optimizer updates never rewrite live state.
            initial = self.rows[0][0][None, :]
            sequence_actions = np.stack([row[1] for row in self.rows])[None, :, :]
            sequence_delta = np.stack([row[2] for row in self.rows])[None, :, :]
            _, grads = self.model.loss_and_gradients(sequence_actions, sequence_delta, initial)
            self.opt.step(grads)
        self.hidden = self.model.update_state(pre, a, d)


def rmse(model, observations, actions):
    delta = np.diff(observations, axis=1)
    pred, _, _ = model.predict_sequence(actions, delta)
    return float(np.sqrt(np.mean((pred - delta) ** 2)))
