"""Predict reward from the next absolute readings, with end-to-end dynamics gradients."""

import numpy as np

from ..transfer.model import SCALE
from .core import Agent, advance, transitions
from .ports import PortPredictor


def pack(past, readings):
    """Append current readings, never a future label. Motor columns on this row are unused."""
    current = np.zeros((*readings.shape[:-1], 1, past.shape[-1]))
    current[..., 0, -readings.shape[-1] :] = readings
    return np.concatenate((past, current), axis=-2)


def examples(observations, actions, rewards, history):
    past, command, delta = transitions(observations, actions, history)
    readings = observations[:, :-1].reshape(-1, observations.shape[-1])
    return pack(past, readings), command, np.column_stack((delta, rewards.ravel()))


class ValuePredictor:
    """One anonymous-port predictor with a scalar output for the resulting reward."""

    advance = staticmethod(advance)

    def __init__(self, seed, *, motion=False, history=8, width=48, features=24):
        self.history = history
        self.width = width
        self.motion = motion
        self.dynamics = PortPredictor(seed, history, width)
        rng = np.random.default_rng([seed, 610])
        self.readout = [
            rng.normal(0, 1.5, features),
            rng.normal(0, 0.6, features),
            rng.normal(0, 0.1 / np.sqrt(features), features),
            np.zeros(1),
        ]
        if motion:
            # At initialization both value functions give identical forecasts.
            self.readout.append(np.zeros((history, features)))
        self.weights = self.dynamics.weights + self.readout

    def _value(self, next_reading, sensor_history):
        slope, bias, out, intercept = self.readout[:4]
        z = next_reading[..., None] * slope + bias
        if self.motion:
            z += sensor_history @ self.readout[4]
        hidden = np.tanh(z)
        pooled = hidden.sum(axis=1) / np.sqrt(next_reading.shape[1])
        return np.tanh(pooled @ out + intercept), (hidden, pooled)

    def forecast(self, past, readings, actions):
        delta = self.dynamics.predict(past, actions)
        history = past[..., actions.shape[1] :].swapaxes(-2, -1)
        value, _ = self._value(readings + delta, history)
        return delta, value

    def loss_and_gradients(self, packed, actions, target, *, with_history=False):
        motors = actions.shape[1]
        past, now = packed[:, :-1], packed[:, -1, motors:]
        delta, reward = target[:, :-1], target[:, -1]
        if delta.shape != now.shape or past.shape[1] != self.history:
            raise ValueError("Expected one target per sensor and a scalar reward")
        predicted, cache = self.dynamics._forward(past, actions)
        readings = now + SCALE * predicted
        history = past[:, :, motors:].swapaxes(1, 2)
        value, (hidden, pooled) = self._value(readings, history)
        error = predicted - delta / SCALE
        norm = np.hypot(1, error)
        loss = np.mean(norm - 1) + 0.5 * np.mean((value - reward) ** 2)
        g = (value - reward) * (1 - value**2) / len(value)
        gradients, d_readings, inner = self._value_backward(readings, history, hidden, pooled, g)
        # A poor reward forecast also trains the same physical prediction.
        grad = error / (norm * error.size) + SCALE * d_readings
        if with_history:
            physical, prior = self.dynamics._backward(cache, grad, with_history=True)
            if self.motion:
                prior[:, :, motors:] += (inner @ self.readout[4].T).swapaxes(1, 2)
            return float(loss), physical + gradients, prior
        return float(loss), self.dynamics._backward(cache, grad) + gradients

    def _value_backward(self, readings, history, hidden, pooled, g):
        """Differentiate the shared reward readout given the gradient on its final logit."""
        slope, _, out, _ = self.readout[:4]
        inner = g[:, None, None] * out * (1 - hidden**2) / np.sqrt(readings.shape[1])
        gradients = [
            (inner * readings[..., None]).sum(axis=(0, 1)),
            inner.sum(axis=(0, 1)),
            pooled.T @ g,
            np.array([g.sum()]),
        ]
        if self.motion:
            gradients.append(history.reshape(-1, self.history).T @ inner.reshape(-1, len(out)))
        return gradients, inner @ slope, inner


class ValueAgent(Agent):
    def connect(self, sensors, motors):
        # The last channel from the environment is the observed scalar reward.
        super().connect(sensors - 1, motors)

    def forecasts(self, observation, candidates, *, horizon):
        """One predicted reward per candidate and step. Preserve the measured history."""
        past, readings = self.past, observation[:-1]
        scores = np.empty((len(candidates), horizon))
        for t in range(horizon):
            delta, predicted = self.model.forecast(past, readings, candidates)
            scores[:, t] = predicted
            if t + 1 < horizon:
                past = self.model.advance(past, candidates, delta)
                readings = readings + delta
        return scores

    def choose(self, observation, candidates, *, horizon, reward=True):
        scores = self.forecasts(observation, candidates, horizon=horizon).sum(axis=1)
        return candidates[np.argmax(scores)].copy()

    def observe(self, action, change, *, before):
        target = change.copy()
        target[-1] += before[-1]  # Recover the absolute reward following this command.
        self.learning.observe(pack(self.past, before[:-1]), action, target)
        self.past = advance(self.past, action, change[:-1])
