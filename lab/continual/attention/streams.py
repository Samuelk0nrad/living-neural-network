"""Variable-length, matched synthetic visits with two-step consequences at each fork."""

from copy import deepcopy

import numpy as np

from ...transfer.model import SCALE
from .. import diverse_training, latency_training
from ..data import LENGTH, SHAPES
from ..goals import shifted_examples
from ..rank_training import STRIDE
from ..worlds import FAMILIES, Batch


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def labelled(init, layout, n, length=LENGTH, *, independent=False):
    """Return readings, actions, fork endpoints and rewards for n visits of one layout.

    The endpoints are held once, held twice, zero once, zero twice. Rewards
    contain the full recorded path first, then the flattened fork outcomes.
    Independent goals retain the centered/shifted mixture for every episode.
    """
    if type(independent) is not bool:
        raise ValueError("Expected a boolean goal flag")
    raw, actions, _ = trajectories(init, layout, n, length)
    return goals(init, raw, actions, independent=independent)


def label(init, raw, actions, *, independent):
    """Apply one goal per recorded path to that path and any number of appended alternatives."""
    n, length, motors = actions.shape
    sensors = raw.shape[-1]
    shifted = shifted_examples(lambda x, u, r, h: r, init)
    scores = shifted(raw, actions, np.empty((n, raw.shape[1] - 1)), None)
    if not independent:
        rng = np.random.default_rng([init, 940, sensors, motors])
        raw, scores = diverse_training._relabel(rng, "future", raw, scores, trajectory_length=length)
    return raw, scores


def goals(init, raw, actions, *, independent):
    n, length = actions.shape[:2]
    sensors, forks = raw.shape[-1], length // STRIDE
    raw, scores = label(init, raw, actions, independent=independent)
    return raw[:, : length + 1], actions, raw[:, length + 1 :].reshape(n, forks, 4, sensors), scores


def trajectories(init, layout, n, length, *, factory=Batch, log_ticks=False):
    """Preserve the exact four endpoints at each fork with optional intermediate readings for scoring."""
    layout = _integer(layout, "layout", 0)
    n = _integer(n, "n")
    length = _integer(length, "length")
    if layout >= len(SHAPES) or length % STRIDE:
        raise ValueError("Expected a training layout, complete four-command blocks and an episode count")
    delays = latency_training.delays(init, layout, n, "ends")
    sensors, motors = SHAPES[layout]
    count = n // len(FAMILIES)
    forks = length // STRIDE
    # Keep one shared array so the same goal transform covers every endpoint.
    raw = np.empty((n, 1 + length + 4 * forks, sensors))
    path = raw[:, : length + 1]
    branches = raw[:, length + 1 :].reshape(n, forks, 4, sensors)
    actions = np.empty((n, length, motors))
    ticks = np.empty((n, length + 4 * forks, 4, sensors)) if log_ticks else None
    for slot, family in enumerate(FAMILIES):
        rows = slice(count * slot, count * (slot + 1))
        rng = np.random.default_rng([init, 30, layout, slot])
        body = factory(rng, count, family=family, sensors=sensors, motors=motors, ticks=4, delay_ticks=delays[rows])
        commands = rng.uniform(-1, 1, (length, count, motors))
        actions[rows] = commands.swapaxes(0, 1)
        path[rows, 0] = body.observation
        zero = np.zeros((count, motors))
        for t, command in enumerate(commands):
            fork = (t + 1) % STRIDE == 0
            if fork:
                # The zero branch inherits the motor command still in flight.
                other = deepcopy(body)
            body.step(command)
            path[rows, t + 1] = body.observation
            if ticks is not None:
                ticks[rows, t] = body.frames
            if fork:
                held = deepcopy(body)
                held.step(command)
                end = branches[rows, t // STRIDE]
                end[:, 0], end[:, 1] = body.observation, held.observation
                if ticks is not None:
                    j = length + 4 * (t // STRIDE)
                    ticks[rows, j], ticks[rows, j + 1] = body.frames, held.frames
                other.step(zero)
                if ticks is not None:
                    ticks[rows, j + 2] = other.frames
                end[:, 2] = other.observation
                other.step(zero)
                end[:, 3] = other.observation
                if ticks is not None:
                    ticks[rows, j + 3] = other.frames

    return raw, actions, ticks


def _past(out, before, after, commands, rewards):
    motors = commands.shape[-1]
    split = motors + after.shape[-1]
    out[..., :motors] = commands
    out[..., motors:split] = np.clip((after - before) / SCALE, -4, 4)
    out[..., split:-2] = after
    out[..., -2] = rewards
    out[..., -1] = 1


def pack(arrays, history, *, rows=None):
    """Pack only queried forks in episode-major order, optionally by flat row indices.

    Each input ends in the current reading. Its history consists exclusively
    of completed main-path transitions, with zero padding and a validity bit.
    Neither branch can write back into this history.
    """
    history = _integer(history, "history")
    observations, actions, endpoints, rewards = arrays
    if actions.ndim != 3 or observations.ndim != 3:
        raise ValueError("Expected batched sequences of commands and readings")
    n, length, motors = actions.shape
    sensors = observations.shape[-1]
    forks = length // STRIDE
    if (
        min(n, length, motors, sensors) < 1
        or length % STRIDE
        or observations.shape != (n, length + 1, sensors)
        or endpoints.shape != (n, forks, 4, sensors)
        or rewards.shape != (n, length + 4 * forks)
    ):
        raise ValueError("Expected one contiguous path and four outcomes per fork")

    times = slice(STRIDE - 1, length, STRIDE)
    split = motors + sensors
    width = split + sensors + 2
    if rows is None:
        # A view over time avoids materializing all windows and discarding
        # three quarters of them. Only queried prefixes enter the output.
        select = (slice(None), slice(None))
        padded = np.zeros((n, history + length - 1, width))
        _past(
            padded[:, history:],
            observations[:, : length - 1],
            observations[:, 1:length],
            actions[:, :-1],
            rewards[:, : length - 1],
        )
        windows = np.lib.stride_tricks.sliding_window_view(padded, history, axis=1)
        packed = np.zeros((n, forks, history + 1, width))
        packed[:, :, :-1] = windows[:, times].swapaxes(-1, -2)
    else:
        # Sparse minibatches gather only their own completed transitions,
        # regardless of how many other episodes are stored.
        rows = np.asarray(rows)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or ((rows < 0) | (rows >= n * forks)).any():
            raise ValueError("Expected valid one-dimensional fork indices")
        select = np.divmod(rows.astype(np.intp, copy=False), forks)
        episodes, fork = select
        steps = (fork[:, None] + 1) * STRIDE - 1 - np.arange(history, 0, -1)
        padding = steps < 0
        steps[padding] = 0
        indices = episodes[:, None], steps
        packed = np.zeros((len(rows), history + 1, width))
        past = packed[:, :-1]
        _past(
            past, observations[indices], observations[episodes[:, None], steps + 1], actions[indices], rewards[indices]
        )
        past[padding] = 0
    current = observations[:, times][select]
    packed[..., -1, motors:split] = current

    proposals = actions[:, times][select].reshape(-1, motors)
    pair = np.stack((proposals, np.zeros_like(proposals)), axis=1)
    future = endpoints[select].reshape(-1, 2, 2, sensors)
    target = np.empty((*future.shape[:-1], sensors + 1))
    target[:, :, 0, :-1] = future[:, :, 0] - current.reshape(-1, 1, sensors)
    target[:, :, 1, :-1] = future[:, :, 1] - future[:, :, 0]
    target[..., -1] = rewards[:, length:].reshape(n, forks, 2, 2)[select].reshape(-1, 2, 2)
    return packed.reshape(-1, history + 1, width), pair, target
