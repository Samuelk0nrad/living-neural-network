"""Bounded source retention and parameter-importance protection for lifelong updates."""

from __future__ import annotations

import numpy as np

from .plasticity import GradientAdam

RETENTION_METHODS = {
    "rehearsal": "Adam on 16 recent plus 16 fixed pretraining transitions, grouped by compatible port shape.",
    "importance": "Adam on recent transitions with diagonal squared-gradient anchoring to birth weights.",
}


def _shape(row):
    return tuple(x.shape for x in row)


def _validate(data):
    if not isinstance(data, (tuple, list)) or len(data) != 3:
        raise ValueError("source must be a (past, actions, delta) tuple")
    arrays = [np.asarray(part, dtype=float) for part in data]
    past, actions, delta = arrays
    if past.ndim not in (2, 3) or actions.ndim != 2 or delta.ndim != 2:
        raise ValueError("source arrays must have batched past and 2D action and delta arrays")
    if not len(actions) or len(past) != len(actions) or len(delta) != len(actions):
        raise ValueError("source arrays must be non-empty and aligned")
    if not (np.isfinite(past).all() and np.isfinite(actions).all() and np.isfinite(delta).all()):
        raise ValueError("source values must be finite")
    return tuple(part.copy() for part in arrays)


class Retention:
    """Apply bounded retention methods to each real transition once.

    ``source`` is used only at construction. Rehearsal keeps a seeded fixed
    sample; importance computes a diagonal gradient-square estimate and drops
    the source arrays immediately.
    """

    WINDOW = 32
    SOURCE_LIMIT = 256
    MIX = 16

    def __init__(self, model, method: str, seed: int, *, source, rate=None):
        if method not in RETENTION_METHODS:
            raise ValueError(f"Unknown retention method: {method}")
        self.model, self.method = model, method
        self.rng = np.random.default_rng(seed)
        self.initial = [w.copy() for w in model.weights] if method == "importance" else None
        self.seen = 0
        self.rows = []
        self.source = {}
        data = _validate(source)
        if rate is None:
            rate = 0.001
        if not np.isfinite(rate) or rate < 0:
            raise ValueError("rate must be finite and nonnegative")
        self.optimizer = GradientAdam(model, rate)
        groups = {}
        if method == "rehearsal":
            selected = self.rng.choice(len(data[1]), size=min(self.SOURCE_LIMIT, len(data[1])), replace=False)
            source_indices = [int(i) for i in selected]
        else:
            source_indices = range(len(data[1]))
        for i in source_indices:
            row = tuple(column[i].copy() for column in data)
            groups.setdefault(_shape(row), []).append(row)
        if method == "rehearsal":
            self.source = groups
        else:
            importance = [np.zeros_like(w) for w in model.weights]
            for rows in groups.values():
                for row in rows:
                    _, grads = model.loss_and_gradients(*(x[None, ...] for x in row))
                    for total, grad in zip(importance, grads, strict=True):
                        total += grad**2
            count = sum(map(len, groups.values()))
            importance = [x / count for x in importance]
            mean = np.mean([x.mean() for x in importance])
            self.importance = [x / max(mean, 1e-12) for x in importance]
        del data, groups

    def observe(self, past: np.ndarray, action: np.ndarray, change: np.ndarray):
        row = tuple(np.asarray(x, dtype=float) for x in (past, action, change))
        if row[0].ndim not in (1, 2) or row[1].ndim != 1 or row[2].ndim != 1 or not row[1].size or not row[2].size:
            raise ValueError("past must be a vector or frame; action and change must be non-empty vectors")
        if not all(np.isfinite(x).all() for x in row):
            raise ValueError("transition values must be finite")
        row = tuple(x.copy() for x in row)
        self.seen += 1
        self.rows.append(row)
        if len(self.rows) > self.WINDOW:
            self.rows.pop(0)
        key = _shape(row)
        recent = [r for r in self.rows if _shape(r) == key]
        n = min(self.MIX, len(recent))
        selected = self.rng.choice(len(recent), size=n, replace=False)
        recent_batch = tuple(np.stack([recent[int(i)][j] for i in selected]) for j in range(3))
        _, grads = self.model.loss_and_gradients(*recent_batch)
        if self.method == "rehearsal" and self.source.get(key):
            old = self.source[key]
            old_idx = self.rng.choice(len(old), size=self.MIX, replace=len(old) < self.MIX)
            old_batch = tuple(np.stack([old[int(i)][j] for i in old_idx]) for j in range(3))
            _, old_grads = self.model.loss_and_gradients(*old_batch)
            grads = [(a + b) * 0.5 for a, b in zip(grads, old_grads, strict=True)]
        elif self.method == "importance":
            grads = [
                g + 0.01 * imp * (w - initial)
                for g, imp, w, initial in zip(grads, self.importance, self.model.weights, self.initial, strict=True)
            ]
        self.optimizer.step(grads)
