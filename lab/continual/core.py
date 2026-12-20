"""Common training and inference for the round-5 experiments.

A data row is a pre-action history, the command sent and the change observed
afterwards. Rows never span two generated episodes. Model inputs contain no
world labels. A sensor can also carry the observed reward.
"""

from __future__ import annotations

import numpy as np

from ..transfer.model import SCALE, Adam, Predictor
from .plasticity import Plasticity


class Temporal(Predictor):
    """Round-4 MLP with configurable context and width, using the common history format."""

    def __init__(self, seed, history=8, width=96):
        self.history, self.width = history, width
        rng = np.random.default_rng(seed)
        self.weights = [
            rng.normal(0, 1 / np.sqrt(4 * history), (4 * history, width)),
            rng.normal(0, 0.5, width),
            rng.normal(0, 0.1 / np.sqrt(width), (width, 6)),
            np.zeros(6),
        ]

    def predict(self, past, actions):
        return super().predict(past.reshape(-1, self.history * 4), actions)

    def loss_and_gradients(self, past, actions, delta):
        return super().loss_and_gradients(past.reshape(-1, self.history * 4), actions, delta)


def transitions(observations, actions, history):
    """Causal examples of shape (rows, history, motors + sensors), actions, raw changes."""
    delta = np.diff(observations, axis=1)
    if history < 1 or actions.ndim != 3 or delta.ndim != 3 or delta.shape[:2] != actions.shape[:2]:
        raise ValueError("Expected one more observation than actions in each episode and positive history")
    pairs = np.concatenate((actions, np.clip(delta / SCALE, -4, 4)), axis=2)
    padded = np.pad(pairs[:, :-1], ((0, 0), (history, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, history, axis=1)
    past = windows.swapaxes(-1, -2).reshape(-1, history, pairs.shape[-1])
    return past, actions.reshape(-1, actions.shape[-1]), delta.reshape(-1, delta.shape[-1])


def train(model, data, seed, *, epochs=6, batch=128, rate=0.002):
    """Each pass visits every example once. Mixed shapes interleave whole minibatches."""
    rng = np.random.default_rng([seed, 2])
    optimizer = Adam(model, rate)
    if not data or min(epochs, batch) < 1:
        raise ValueError("Need at least one dataset, epoch and example per batch")
    for _ in range(epochs):
        schedule = []
        for i, (past, actions, delta) in enumerate(data):
            if not len(actions) or len(past) != len(actions) or len(delta) != len(actions):
                raise ValueError("Expected aligned, non-empty data arrays")
            order = rng.permutation(len(actions))
            schedule.extend((i, order[start : start + batch]) for start in range(0, len(actions), batch))
        if len(data) > 1:
            rng.shuffle(schedule)
        for i, rows in schedule:
            optimizer.update(*(column[rows] for column in data[i]))
    return optimizer.steps


def prediction_error(model, data):
    """RMSE on observed transitions, with no mutation of the model or the living agent."""
    past, actions, delta = data
    error = model.predict(past, actions) - delta
    return float(np.sqrt(np.mean(error**2)))


def advance(past, actions, changes):
    """Append a transition for each proposed future, leaving the measured past intact."""
    frame = np.concatenate((actions, np.clip(changes / SCALE, -4, 4)), axis=-1)
    previous = np.broadcast_to(past, (*frame.shape[:-1], *past.shape[-2:]))
    return np.concatenate((previous[..., 1:, :], frame[..., None, :]), axis=-2)


class Agent:
    """One learner per life. The caller supplies command candidates and a scoring rule."""

    def __init__(self, model, method, seed, *, rate=None, update=Plasticity):
        self.model = model
        self.learning = update(model, method, seed, rate=rate)
        self.past = None
        self.shape = None

    def connect(self, sensors, motors):
        if self.shape == (sensors, motors):
            return
        if min(sensors, motors) < 1:
            raise ValueError("Need both readings and commands")
        self.shape = (sensors, motors)
        # With a different port count there is no correspondence between anonymous
        # columns. Only the incompatible short context is discarded. All weights,
        # optimizer statistics and replay survive. Same-shape changes are invisible.
        self.past = np.zeros((self.model.history, sensors + motors))

    def observe(self, action, change, *, before=None):
        self.learning.observe(self.past, action, change)
        self.past = advance(self.past, action, change)

    def imagine(self, candidates, horizon):
        """Hold every candidate constant. Return cumulative sensor changes by step."""
        past = self.past
        predictions = []
        for step in range(horizon):
            delta = self.model.predict(past, candidates)
            predictions.append(delta)
            if step + 1 < horizon:
                past = advance(past, candidates, delta)
        return np.cumsum(predictions, axis=0)

    def choose(self, observation, candidates, *, horizon, reward=False):
        futures = self.imagine(candidates, horizon)
        if reward:
            # The last reading is reward. Its current value is common to all candidates.
            score = futures[:, :, -1].sum(axis=0)
        else:
            score = -np.sum((observation + futures[-1]) ** 2, axis=1)
        return candidates[np.argmax(score)].copy()
