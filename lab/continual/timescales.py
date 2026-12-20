"""Generic fast and slow parameter timescales for online prediction."""

from __future__ import annotations

import numpy as np

from .plasticity import GradientAdam

TIMESCALE_METHODS = {
    "fast_only": "Recent-transition fitting with a transient displacement that decays to birth weights.",
    "consolidation": "Recent fitting with per-parameter persistence from agreement on successive real transitions.",
}


class Timescales:
    """Fit a bounded recent window into fast weights and optionally consolidate agreement."""

    WINDOW = 32
    RATE = 0.0001
    DECAY = 0.99
    CONSOLIDATE = 0.01

    def __init__(self, model, method: str, seed: int, *, rate=None):
        if method not in TIMESCALE_METHODS:
            raise ValueError(f"Unknown timescale method: {method}")
        self.model, self.method = model, method
        self.rate = self.RATE if rate is None else float(rate)
        if not np.isfinite(self.rate) or self.rate < 0:
            raise ValueError("rate must be finite and nonnegative")
        self.slow = [w.copy() for w in model.weights]
        self.fast = [np.zeros_like(w) for w in model.weights]
        # GradientAdam owns references to these arrays, so updates and decay stay in place.
        self.optimizer = GradientAdam(_WeightHolder(self.fast), self.rate)
        self.agreement = [np.zeros_like(w) for w in model.weights] if method == "consolidation" else None
        self.rows = []
        self.pending_gradient = None
        self.seen = 0

    @staticmethod
    def _shape(row):
        return tuple(part.shape for part in row)

    def _publish(self):
        for weight, slow, fast in zip(self.model.weights, self.slow, self.fast, strict=True):
            weight[:] = slow + fast

    def _consolidate(self, row):
        # A fresh transition is the only feedback used to decide persistence.
        _, current = self.model.loss_and_gradients(row[0][None, ...], row[1][None, ...], row[2][None, ...])
        if self.pending_gradient is not None:
            for slow, fast, agreement, prior, now in zip(
                self.slow, self.fast, self.agreement, self.pending_gradient, current, strict=True
            ):
                same = (prior * now) > 0
                agreement *= 1.0 - self.CONSOLIDATE
                agreement += self.CONSOLIDATE * same
                # Only displacement supported by consecutive, separate observations persists.
                slow += self.CONSOLIDATE * agreement * fast
                fast *= 1.0 - self.CONSOLIDATE * agreement
        self.pending_gradient = [g.copy() for g in current]

    def observe(self, past, action, delta):
        past, action, delta = (np.asarray(x, dtype=float) for x in (past, action, delta))
        if past.ndim not in (1, 2) or action.ndim != 1 or delta.ndim != 1 or not action.size or not delta.size:
            raise ValueError("past must be a vector or frame; action and delta must be nonempty vectors")
        if not all(np.isfinite(x).all() for x in (past, action, delta)):
            raise ValueError("transition values must be finite")
        row = (past.copy(), action.copy(), delta.copy())
        self.seen += 1
        if self.method == "consolidation":
            self._consolidate(row)

        for part in self.fast:
            part *= self.DECAY
        if len(self.rows) == self.WINDOW:
            self.rows.pop(0)
        self.rows.append(row)
        key = self._shape(row)
        batch = [item for item in self.rows if self._shape(item) == key]
        _, gradients = self.model.loss_and_gradients(
            np.stack([r[0] for r in batch]), np.stack([r[1] for r in batch]), np.stack([r[2] for r in batch])
        )
        self.optimizer.step(gradients)
        self._publish()


class _WeightHolder:
    """Minimal model-like holder allowing GradientAdam to update fast arrays."""

    def __init__(self, weights):
        self.weights = weights
