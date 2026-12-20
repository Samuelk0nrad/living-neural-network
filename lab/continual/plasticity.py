"""Small, generic weight-update rules for a predictor's observed lifetime."""

from __future__ import annotations

import numpy as np

METHODS = {
    "online": "Pilot Adam (0.001), fitting the latest 32 observed transitions.",
    "frozen": "No weight updates; the supplied predictor remains unchanged.",
    "slow": "Pilot Adam with a 10x smaller step size and latest-32 fitting.",
    "replay": "Pilot-rate Adam on a seeded sample from a bounded lifetime reservoir.",
    "anchored": "Pilot Adam on latest-32 data with a small pull toward birth weights.",
    "adaptive": "Pilot Adam with its step size reduced when observed batch error is high.",
}


class GradientAdam:
    """Adam accepting explicit gradients, with the original pilot arithmetic."""

    def __init__(self, model, rate):
        self.model, self.rate = model, rate
        self.mean = [np.zeros_like(w) for w in model.weights]
        self.square = [np.zeros_like(w) for w in model.weights]
        self.steps = 0

    def step(self, gradients, scale=1.0):
        self.steps += 1
        rate = self.rate * scale * np.sqrt(1 - 0.999**self.steps) / (1 - 0.9**self.steps)
        for weight, mean, square, grad in zip(self.model.weights, self.mean, self.square, gradients, strict=True):
            mean *= 0.9
            mean += 0.1 * grad
            square *= 0.999
            square += 0.001 * grad**2
            weight -= rate * mean / (np.sqrt(square) + 1e-8)


class Plasticity:
    """Apply a named generic update rule to each real transition once."""

    WINDOW = 32
    MEMORY = 256

    def __init__(self, model, method: str, seed: int, *, rate=None):
        if method not in METHODS:
            raise ValueError(f"Unknown plasticity method: {method}")
        self.model, self.method = model, method
        self.rng = np.random.default_rng(seed)
        self.initial = [w.copy() for w in model.weights] if method == "anchored" else None
        default_rate = 0.0001 if method == "slow" else 0.001
        self.optimizer = None if method == "frozen" else GradientAdam(model, default_rate if rate is None else rate)
        if self.optimizer is not None and (not np.isfinite(self.optimizer.rate) or self.optimizer.rate < 0):
            raise ValueError("rate must be finite and nonnegative")
        self.rows = []
        self.seen = 0

    def observe(self, past: np.ndarray, action: np.ndarray, delta: np.ndarray):
        """Consume one causal, real transition; input arrays are copied before retention."""
        past = np.asarray(past, dtype=float)
        action = np.asarray(action, dtype=float)
        delta = np.asarray(delta, dtype=float)
        if past.ndim not in (1, 2) or action.ndim != 1 or delta.ndim != 1 or not (action.size and delta.size):
            raise ValueError("past must be a 1D vector or 2D frame; action and delta must be 1D vectors")
        if not (np.isfinite(past).all() and np.isfinite(action).all() and np.isfinite(delta).all()):
            raise ValueError("transition values must be finite")
        row = (past.copy(), action.copy(), delta.copy())
        self.seen += 1
        if self.method == "frozen":
            return
        if self.method == "online":
            # Match Learner.recent exactly: after filling, batch rows remain in
            # physical ring order rather than being rotated to chronological order.
            slot = (self.seen - 1) % self.WINDOW
            if len(self.rows) < self.WINDOW:
                self.rows.append(row)
            else:
                self.rows[slot] = row
            key = self._shape(row)
            batch = [item for item in self.rows if self._shape(item) == key]
        elif self.method == "replay":
            if len(self.rows) < self.MEMORY:
                self.rows.append(row)
            else:
                slot = int(self.rng.integers(self.seen))
                if slot < self.MEMORY:
                    self.rows[slot] = row
            key = self._shape(row)
            compatible = [item for item in self.rows if self._shape(item) == key]
            if not compatible:
                compatible = [row]
            count = min(self.WINDOW, len(compatible))
            selected = self.rng.choice(len(compatible), size=count, replace=False)
            batch = [compatible[i] for i in selected]
        else:
            self.rows.append(row)
            if len(self.rows) > self.WINDOW:
                self.rows.pop(0)
            key = self._shape(row)
            batch = [item for item in self.rows if self._shape(item) == key]
        past_batch, action_batch, delta_batch = (np.stack([r[i] for r in batch]) for i in range(3))
        loss, gradients = self.model.loss_and_gradients(past_batch, action_batch, delta_batch)
        if self.method == "anchored":
            # L2 weight anchoring, with a deliberately modest coefficient.
            gradients = [
                g + 0.01 * (w - initial)
                for g, w, initial in zip(gradients, self.model.weights, self.initial, strict=True)
            ]
        scale = 1.0
        if self.method == "adaptive":
            # High current prediction error is weaker evidence for a stable update.
            scale = float(np.clip(1.0 / (1.0 + loss), 0.1, 1.0))
        self.optimizer.step(gradients, scale)

    @staticmethod
    def _shape(row):
        return tuple(part.shape for part in row)
