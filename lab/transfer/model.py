"""One learned action-conditioned predictor for all bodies in the pilot."""

from __future__ import annotations

import numpy as np

HISTORY = 8
WIDTH = 96
SCALE = 0.1  # Common unit for observed changes, independent of body or seed.
GRID = np.array([(x, y) for x in np.linspace(-1, 1, 5) for y in np.linspace(-1, 1, 5)])


def examples(observations, actions):
    """Build causal windows. Row t ends with the response to command t-1."""
    delta = np.diff(observations, axis=1)
    pairs = np.concatenate((actions, np.clip(delta / SCALE, -4, 4)), axis=2)
    padded = np.pad(pairs, ((0, 0), (HISTORY, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded[:, :-1], HISTORY, axis=1)
    past = windows.swapaxes(-1, -2).reshape(-1, 4 * HISTORY)
    return past, actions.reshape(-1, 2), delta.reshape(-1, 2)


class Predictor:
    """A temporal MLP. The last layer predicts a local affine response to a command."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.weights = [
            rng.normal(0, 1 / np.sqrt(4 * HISTORY), (4 * HISTORY, WIDTH)),
            rng.normal(0, 0.5, WIDTH),
            rng.normal(0, 0.1 / np.sqrt(WIDTH), (WIDTH, 6)),
            np.zeros(6),
        ]

    def save(self, path):
        np.savez(path, **dict(zip(("w", "b", "v", "c"), self.weights, strict=True)))

    @classmethod
    def load(cls, path):
        model = cls(0)
        with np.load(path, allow_pickle=False) as arrays:
            for name, weight in zip(("w", "b", "v", "c"), model.weights, strict=True):
                data = arrays[name]
                if data.shape != weight.shape or data.dtype != weight.dtype or not np.isfinite(data).all():
                    raise ValueError(f"Invalid parameter {name}")
                weight[:] = data
        return model

    def _encode(self, past):
        w, b, v, c = self.weights
        hidden = np.tanh(past @ w + b)
        return hidden, (hidden @ v + c).reshape(-1, 3, 2)

    def predict(self, past, actions):
        """One history per command, or many hypothetical commands for one history."""
        _, response = self._encode(past)
        return SCALE * (response[:, 0] + np.einsum("bi,bij->bj", actions, response[:, 1:]))

    def loss_and_gradients(self, past, actions, delta):
        """Pseudo-Huber error limits the influence of target jumps during a life."""
        hidden, response = self._encode(past)
        query = np.column_stack((np.ones(len(actions)), actions))
        error = np.einsum("bi,bij->bj", query, response) - delta / SCALE
        norm = np.sqrt(1 + error**2)
        grad = error / (norm * error.size)
        output = (query[:, :, None] * grad[:, None, :]).reshape(len(actions), 6)
        inner = (output @ self.weights[2].T) * (1 - hidden**2)
        return np.mean(norm - 1), [past.T @ inner, inner.sum(0), hidden.T @ output, output.sum(0)]


class Adam:
    """Fresh optimizer state at birth, including for brains loaded from pretraining."""

    def __init__(self, model, rate):
        self.model = model
        self.rate = rate
        self.mean = [np.zeros_like(w) for w in model.weights]
        self.square = [np.zeros_like(w) for w in model.weights]
        self.steps = 0

    def update(self, past, actions, delta):
        _, gradients = self.model.loss_and_gradients(past, actions, delta)
        self.steps += 1
        rate = self.rate * np.sqrt(1 - 0.999**self.steps) / (1 - 0.9**self.steps)
        for w, m, v, g in zip(self.model.weights, self.mean, self.square, gradients, strict=True):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g**2
            w -= rate * m / (np.sqrt(v) + 1e-8)


class Learner:
    """A fresh lifetime with optional weight updates and always-current history."""

    def __init__(self, model: Predictor, *, frozen=False, horizon=1):
        if horizon < 1:
            raise ValueError("Planning horizon must be positive")
        self.horizon = horizon
        self.model = model
        self.optimizer = None if frozen else Adam(model, 0.001)
        self.past = np.zeros(4 * HISTORY)
        self.recent = np.empty((32, self.past.size + 4))
        self.seen = 0

    def choose(self, observation):
        past = self.past
        change = self.model.predict(past, GRID)
        forecast = observation + change
        for _ in range(1, self.horizon):
            # Roll out a private history per candidate. Imagined transitions
            # never reach the optimizer or the actual lifetime's memory.
            previous = np.broadcast_to(past, (len(GRID), self.past.size))
            past = np.column_stack((previous[:, 4:], GRID, np.clip(change / SCALE, -4, 4)))
            change = self.model.predict(past, GRID)
            forecast += change
        return GRID[np.argmin(np.sum(forecast**2, axis=1))].copy()

    def observe(self, action, delta):
        if self.optimizer is not None:
            self.recent[self.seen % len(self.recent)] = np.concatenate((self.past, action, delta))
            batch = self.recent[: self.seen + 1]
            self.optimizer.update(batch[:, :-4], batch[:, -4:-2], batch[:, -2:])
        self.seen += 1
        self.past[:-4] = self.past[4:]
        self.past[-4:-2] = action
        self.past[-2:] = np.clip(delta / SCALE, -4, 4)
