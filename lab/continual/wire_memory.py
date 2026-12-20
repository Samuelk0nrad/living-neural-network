"""Replace each wire's fixed history by the same learned recurrent update."""

from collections import deque

import numpy as np

from ..transfer.model import SCALE
from .gated import cell_backward, cell_step, cell_weights
from .plasticity import GradientAdam
from .value import ValueAgent, ValuePredictor, pack


def wire_values(actions, changes):
    """The same per-decision frame as the ordinary temporal predictor."""
    return np.concatenate((actions, np.clip(changes / SCALE, -4, 4)), axis=-1)


class WireMemory(ValuePredictor):
    """One gated cell, applied independently to any number of scalar wires."""

    def __init__(self, seed, *, history=8, width=46):
        super().__init__(seed, history=history, width=width, motion=True)
        self.cell = cell_weights(np.random.default_rng([seed, 711]), 1, history)
        self.weights.extend(self.cell)

    def advance(self, past, actions, changes):
        """One real transition or a batch of private imagined transitions."""
        frame = wire_values(actions, changes)
        shape = (*frame.shape, self.history)
        earlier = np.broadcast_to(past.swapaxes(-1, -2), shape).reshape(-1, self.history)
        current, _ = cell_step(self.cell, earlier, frame.reshape(-1, 1))
        return current.reshape(shape).swapaxes(-1, -2)

    def measured_states(self, readings, commands, targets, initial=None):
        """Prefix states just before each command, using only earlier measurements."""
        n, steps, motors = commands.shape
        sensors = readings.shape[2]
        if readings.shape != (n, steps, sensors) or targets.shape != (n, steps, sensors + 1):
            raise ValueError("Expected one current reading, observed change and real reward per decision")
        if min(n, steps, motors, sensors) <= 0:
            raise ValueError("Expected a non-empty batch of wired sequences")
        wires = sensors + motors
        if initial is None:
            initial = np.zeros((n, self.history, wires))
        if initial.shape != (n, self.history, wires):
            raise ValueError("Initial state must match this batch and interface")
        frames = wire_values(commands, targets[..., :-1])
        states = np.empty((n, steps, wires, self.history))
        states[:, 0] = initial.swapaxes(1, 2)
        caches = []
        # The final frame is a target only. No prediction consumes its successor state.
        for t in range(steps - 1):
            prior = states[:, t].reshape(-1, self.history)
            next_state, saved = cell_step(self.cell, prior, frames[:, t].reshape(-1, 1))
            states[:, t + 1] = next_state.reshape(n, wires, self.history)
            caches.append(saved)
        return states, caches

    def through_history(self, states, caches, direct):
        """Propagate gradients on prefix states through the measured trajectory."""
        cell_grad = [np.zeros_like(w) for w in self.cell]
        future = direct[:, -1].reshape(-1, self.history)
        for t in range(states.shape[1] - 2, -1, -1):
            prior = states[:, t].reshape(-1, self.history)
            future = cell_backward(self.cell, cell_grad, prior, caches[t], future)
            future += direct[:, t].reshape(-1, self.history)
        return cell_grad

    def loss_and_gradients(self, readings, commands, targets, initial=None):
        """Each loss sees only state preceding this command. Backpropagate through real frames."""
        states, caches = self.measured_states(readings, commands, targets, initial)
        n, steps, wires, _ = states.shape
        motors, sensors = commands.shape[-1], readings.shape[-1]
        packed = pack(states.swapaxes(-1, -2), readings).reshape(n * steps, self.history + 1, wires)
        loss, gradients, state_grad = super().loss_and_gradients(
            packed, commands.reshape(-1, motors), targets.reshape(-1, sensors + 1), with_history=True
        )
        direct = state_grad.swapaxes(1, 2).reshape(n, steps, wires, self.history)
        return loss, gradients + self.through_history(states, caches, direct)


class WireAgent(ValueAgent):
    """Carry the state indefinitely. Truncate only the real examples used for gradients."""

    def __init__(self, model, method, seed):
        if method not in ("frozen", "slow"):
            raise ValueError("The wire memory comparison uses frozen or slow weights")
        self.model = model
        self.optimizer = GradientAdam(model, 0.0001) if method == "slow" else None
        self.rows = deque(maxlen=32)
        self.shape = self.past = None

    def connect(self, sensors, motors):
        if self.shape != (sensors - 1, motors):
            self.rows.clear()
        super().connect(sensors, motors)

    def observe(self, action, change, *, before):
        if self.optimizer is not None:
            target = change.copy()
            target[-1] += before[-1]
            self.rows.append((self.past.copy(), before[:-1].copy(), action.copy(), target))
            _, readings, commands, targets = zip(*self.rows, strict=True)
            batch = (np.stack(items)[None] for items in (readings, commands, targets))
            _, grad = self.model.loss_and_gradients(*batch, initial=self.rows[0][0][None])
            self.optimizer.step(grad)
        self.past = self.model.advance(self.past, action, change[:-1])


class FixedSequence:
    """Use complete training episodes and the original eight-step prediction rule."""

    def __init__(self, seed, *, history=8, width=48):
        self.model = ValuePredictor(seed, history=history, width=width, motion=True)
        self.weights = self.model.weights
        self.history = history

    def loss_and_gradients(self, readings, commands, targets):
        n, steps, motors = commands.shape
        frames = wire_values(commands, targets[..., :-1])
        padded = np.pad(frames[:, :-1], ((0, 0), (self.history, 0), (0, 0)))
        history = np.lib.stride_tricks.sliding_window_view(padded, self.history, axis=1).swapaxes(-1, -2)
        packed = pack(history, readings).reshape(n * steps, self.history + 1, frames.shape[-1])
        return self.model.loss_and_gradients(
            packed, commands.reshape(-1, motors), targets.reshape(-1, targets.shape[-1])
        )
