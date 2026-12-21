"""Pair a generated visit with a second objective on exactly the same observations."""

import numpy as np

from ..data import LENGTH
from . import scale_data, streams

VARIANTS = ("opposite", "source")


def _block(seed, layout, variant):
    n = scale_data.EPISODES
    raw, actions, _ = streams.trajectories(seed, layout, n, LENGTH)
    original = streams.goals(seed, raw, actions, independent=False)
    batch = streams.pack(original, 8)
    sensors, motors = raw.shape[-1], actions.shape[-1]
    if variant == "source" and sensors < 4:
        packed, _, target = batch
    else:
        if variant == "opposite":
            # ||-x - g||² = ||x - (-g)||². Only the scorer sees the negation.
            scoring = -raw
        else:
            # Randomize the assignment of both target components, once per
            # visit. Exclude both orientations of the original source.
            pairs = np.array([(i, j) for i in range(sensors) for j in range(sensors) if i != j and max(i, j) >= 2])
            rng = np.random.default_rng([seed, 7331, layout])
            choice = pairs[rng.integers(len(pairs), size=n)]
            scoring = raw.copy()
            scoring[..., :2] = np.take_along_axis(raw, choice[:, None, :], axis=2)

        # Retain the full layout shape so shifted_examples draws identical
        # targets. Restore the exact reached half selected by streams.goals.
        rewards = streams.goals(seed, scoring, actions, independent=True)[-1]
        reached = np.random.default_rng([seed, 940, sensors, motors]).permutation(n)[: n // 2]
        rewards[reached] = original[-1][reached]
        packed, _, target = streams.pack((*original[:-1], rewards), 8)
    twin = np.concatenate((packed[:, :-1, -2], target[..., -1].reshape(-1, 4)), axis=1)
    return *batch, twin


def dataset(init, layout, count, variant):
    """Return the unchanged scale arrays and [eight past rewards, four fork rewards] per row."""
    if variant not in VARIANTS:
        raise ValueError("Expected an opposite-target or alternative-source twin")
    count = streams._integer(count, "count")
    result = None
    for block in range(count):
        batch = _block(scale_data.block_seed(init, block), layout, variant)
        if count == 1:
            return batch
        if result is None:
            result = tuple(np.empty((count * len(a), *a.shape[1:]), dtype=a.dtype) for a in batch)
        for out, a in zip(result, batch, strict=True):
            out[block * len(a) : (block + 1) * len(a)] = a
    return result
