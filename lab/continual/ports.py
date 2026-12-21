"""A shared transition model for anonymous sensor and motor channels."""

from __future__ import annotations

import numpy as np

from ..transfer.model import SCALE


class PortPredictor:
    """Predict raw sensor changes from past transitions and a candidate command.

    Histories are oldest first. Each row has the previous motor commands
    followed by the corresponding sensor changes, clipped to ±4 after division
    by SCALE. Channel order must stay consistent *within* a history.
    """

    def __init__(self, seed: int, history: int = 8, width: int = 32):
        if history < 1 or width < 1:
            raise ValueError("History and width must be positive")
        self.history = history
        self.width = width
        rng = np.random.default_rng(seed)
        self.weights = [
            rng.normal(0, 1 / np.sqrt(history), (history, 2 * width)),  # sensor drift and sensitivity
            rng.normal(0, 0.3, 2 * width),
            rng.normal(0, 0.3 / np.sqrt(width), (width, width)),  # shared sensor context
            rng.normal(0, 1 / np.sqrt(history), (history, width)),  # motor history
            rng.normal(0, 0.3, width),
            rng.normal(0, 1, width),  # candidate command
            rng.normal(0, 0.3, width),
            rng.normal(0, 0.1 / np.sqrt(width), width),  # shared scalar readout
            np.zeros(1),
        ]

    def _inputs(self, past, actions):
        past = np.asarray(past, dtype=float)
        actions = np.asarray(actions, dtype=float)
        if past.ndim == 2:
            past = past[None]
        if actions.ndim != 2 or not actions.size:
            raise ValueError("Expected (batch, motors) with at least one command and motor")
        if past.ndim != 3 or past.shape[1] != self.history or past.shape[2] <= actions.shape[1]:
            raise ValueError("Expected history rows with all motors followed by at least one sensor")
        if len(past) not in (1, len(actions)):
            raise ValueError("Provide one history or one history per command")
        return past, actions

    def _forward(self, past, actions, *, valid=None, extra=None):
        # A dense projection already treats zero padding as zero contribution.
        # Models that normalize across time also need the explicit validity mask.
        ws, bs, context, wm, bm, wa, ba, out, bias = self.weights
        motors = actions.shape[1]
        sensors = past.shape[2] - motors
        channels = past.swapaxes(1, 2)
        x = channels[:, motors:].reshape(-1, self.history)
        u = channels[:, :motors].reshape(-1, self.history)
        features = (x @ ws + bs).reshape(len(past), sensors, 2 * self.width)
        local, gain = features[..., : self.width], features[..., self.width :]
        state = np.tanh(local)
        shared = state.mean(axis=1) @ context

        # A motor's past and proposed action interact *before* pooling. The
        # sensor-specific gain distributes over the sum, so each sensor can
        # respond differently to each motor without a sensors × motors tensor.
        motor = np.tanh(u @ wm + bm).reshape(len(past), motors, self.width)
        command = np.tanh(actions[..., None] * wa + ba)
        message = (motor * command).sum(axis=1) / np.sqrt(motors)
        drive = local + shared[:, None] + gain * message[:, None]
        hidden = np.tanh(drive if extra is None else drive + extra)
        return hidden @ out + bias, (x, u, state, gain, motor, actions, command, message, hidden)

    def predict(self, past, actions, *, valid=None):
        """Return (batch, sensors) deltas. One history can serve many candidates."""
        predicted, _ = self._forward(*self._inputs(past, actions), valid=valid)
        return SCALE * predicted

    def loss_and_gradients(self, past, actions, delta):
        """Mean pseudo-Huber loss in normalized units and one gradient per weight."""
        past, actions = self._inputs(past, actions)
        batch, motors = actions.shape
        sensors = past.shape[2] - motors
        delta = np.asarray(delta, dtype=float)
        if delta.shape != (batch, sensors):
            raise ValueError("Expected one raw change per sensor and command")
        past = np.broadcast_to(past, (batch, *past.shape[1:]))
        predicted, cache = self._forward(past, actions)
        error = predicted - delta / SCALE
        norm = np.hypot(1, error)
        grad = error / (norm * error.size)
        return float(np.mean(norm - 1)), self._backward(cache, grad)

    def _backward(self, cache, grad, *, with_history=False):
        """Propagate a gradient on normalized change, including any downstream loss."""
        x, u, state, gain, motor, actions, command, message, hidden = cache
        _, _, context, _, _, _, _, out, _ = self.weights
        sensors = grad.shape[1]
        motors = command.shape[1]

        # The local features reach the output directly and through all sensors.
        inner = grad[..., None] * out * (1 - hidden**2)
        shared_grad = inner.sum(axis=1)
        local_grad = inner + (1 - state**2) * (shared_grad @ context.T / sensors)[:, None]
        sensor_grad = np.concatenate((local_grad, inner * message[:, None]), axis=2)
        sensor_grad = sensor_grad.reshape(-1, 2 * self.width)

        message_grad = (inner * gain).sum(axis=1, keepdims=True) / np.sqrt(motors)
        motor_grad = (message_grad * command * (1 - motor**2)).reshape(-1, self.width)
        command_grad = message_grad * motor * (1 - command**2)
        gradients = [
            x.T @ sensor_grad,
            sensor_grad.sum(axis=0),
            state.mean(axis=1).T @ shared_grad,
            u.T @ motor_grad,
            motor_grad.sum(axis=0),
            (command_grad * actions[..., None]).sum(axis=(0, 1)),
            command_grad.sum(axis=(0, 1)),
            hidden.reshape(-1, self.width).T @ grad.ravel(),
            np.array([grad.sum()]),
        ]
        if with_history:
            dx = (sensor_grad @ self.weights[0].T).reshape(len(grad), sensors, self.history)
            du = (motor_grad @ self.weights[3].T).reshape(len(grad), motors, self.history)
            return gradients, np.concatenate((du, dx), axis=1).swapaxes(1, 2)
        return gradients

    def rollout(self, past, commands, *, valid=None):
        """Predict raw (batch, steps, sensors) changes on private, imagined histories.

        For a padded prefix pass one validity bit per row, shared or per
        history. Omission denotes a full history, including real zero rows.
        Each imagined transition becomes available to the following forecast.
        """
        commands = np.asarray(commands, dtype=float)
        if commands.ndim != 3 or not commands.shape[1]:
            raise ValueError("Expected (batch, steps, motors) with at least one step")
        batch, steps, motors = commands.shape
        past, _ = self._inputs(past, commands[:, 0])
        if valid is not None:
            valid = np.asarray(valid)
            if valid.shape not in ((self.history,), (1, self.history), past.shape[:2]):
                raise ValueError("Expected one validity bit per history row")
            if not np.all((valid == 0) | (valid == 1)):
                raise ValueError("History validity must be binary")
        changes = np.empty((batch, steps, past.shape[2] - motors))
        imagined = np.empty((batch, *past.shape[1:]))
        for step in range(steps):
            action = commands[:, step]
            changes[:, step] = self.predict(past, action, valid=valid)
            if step + 1 < steps:
                imagined[:, :-1] = past[:, 1:]
                imagined[:, -1, :motors] = action
                imagined[:, -1, motors:] = np.clip(changes[:, step] / SCALE, -4, 4)
                past = imagined
                if valid is not None:
                    valid = np.concatenate((valid[..., 1:], np.ones_like(valid[..., :1])), axis=-1)
        return changes
