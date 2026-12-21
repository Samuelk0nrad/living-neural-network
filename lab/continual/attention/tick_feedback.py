"""Score the same simulated visits at either command endpoints or all four physics ticks."""

import numpy as np

from .. import diverse_training
from ..data import SHAPES
from ..goals import shifted_examples
from ..rank_training import STRIDE


def score(init, layout, path, commands, ticks, *, average):
    """Return full relabeled endpoints and one scalar per recorded or forked command.

    The complete endpoint path comes first so the original goal draws cannot
    address an intermediate reading. Extra frames are used only for scoring.
    """
    if (
        isinstance(layout, bool)
        or not isinstance(layout, (int, np.integer))
        or not 0 <= layout < len(SHAPES)
        or type(average) is not bool
        or commands.ndim != 3
    ):
        raise ValueError("Expected a training layout, batched commands and a boolean averaging flag")
    n, length, motors = commands.shape
    sensors, expected_motors = SHAPES[layout]
    intervals = length + 4 * (length // STRIDE)
    if (
        min(n, length) < 1
        or length % STRIDE
        or motors != expected_motors
        or path.shape != (n, 1 + intervals, sensors)
        or ticks.shape != (n, intervals, 4, sensors)
        or not np.array_equal(path[:, 1:], ticks[:, :, -1])
    ):
        raise ValueError("Each main-path or branch endpoint must match its fourth tick")
    if not (np.isfinite(path[:, 0]).all() and np.isfinite(commands).all() and np.isfinite(ticks).all()):
        raise ValueError("Expected finite readings and requests")

    raw = path
    if average:
        # Append only ticks 1–3. Tick 4 is already present in the original prefix.
        raw = np.empty((n, 1 + 4 * intervals, sensors), dtype=path.dtype)
        raw[:, : 1 + intervals] = path
        raw[:, 1 + intervals :].reshape(n, intervals, 3, sensors)[:] = ticks[:, :, :3]
    shifted = shifted_examples(lambda x, u, r, h: r, init)
    rewards = shifted(raw, commands, np.empty((n, raw.shape[1] - 1)), None)
    rng = np.random.default_rng([init, 940, sensors, motors])
    readings, rewards = diverse_training._relabel(rng, "future", raw, rewards, trajectory_length=length)
    if not average:
        return readings, rewards

    earlier = rewards[:, intervals:].reshape(n, intervals, 3)
    by_tick = np.concatenate((earlier, rewards[:, :intervals, None]), axis=2)
    return readings[:, : 1 + intervals].copy(), by_tick.mean(axis=2)
