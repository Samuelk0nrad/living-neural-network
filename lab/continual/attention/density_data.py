"""Vary the number of anonymous readings without changing worlds, goals or commands."""

import hashlib

import numpy as np

from ..data import SHAPES
from . import scale_data, streams

LAYOUTS = {"standard": SHAPES, "expanded": ((1, 1), (2, 2), (12, 3), (36, 2))}


def labelled(init, layout, variant, n=scale_data.EPISODES):
    """Append linear sensor mixtures after goal relabelling, then shuffle once per visit."""
    if variant not in LAYOUTS:
        raise ValueError("Unknown sensor layout variant")
    path, actions, endpoints, rewards = streams.labelled(init, layout, n)
    old, new = path.shape[-1], LAYOUTS[variant][layout][0]
    if old == new:
        return path, actions, endpoints, rewards

    rng = np.random.default_rng([init, 7321, layout])
    weights = rng.standard_normal((n, new - old, old))
    weights /= np.linalg.norm(weights, axis=-1, keepdims=True)
    order = np.stack([rng.permutation(new) for _ in range(n)])
    # One observation map spans the recorded path and both two-step branches.
    raw = np.concatenate((path, endpoints.reshape(n, -1, old)), axis=1)
    augmented = np.concatenate((raw, raw @ weights.swapaxes(1, 2)), axis=-1)
    measured = np.take_along_axis(augmented, order[:, None, :], axis=-1)
    split = path.shape[1]
    branches = measured[:, split:].reshape(*endpoints.shape[:-1], new)
    return measured[:, :split], actions, branches, rewards


def dataset(init, layout, variant, blocks=8):
    """Pack each block separately to bound working memory for the largest layout."""
    blocks = streams._integer(blocks, "blocks")
    result = None
    for block in range(blocks):
        seed = scale_data.block_seed(init, block)
        batch = streams.pack(labelled(seed, layout, variant), 8)
        if blocks == 1:
            return batch
        if result is None:
            result = tuple(np.empty((blocks * len(a), *a.shape[1:]), dtype=a.dtype) for a in batch)
        for out, a in zip(result, batch, strict=True):
            out[block * len(a) : (block + 1) * len(a)] = a
    return result


def prepare(init, variant):
    """Hash the first and all eight blocks in the original scale study's array order."""
    data = [dataset(init, layout, variant) for layout in range(len(SHAPES))]
    hashes = {}
    for count in (1, 8):
        digest = hashlib.sha256()
        for group in data:
            for array in group:
                digest.update(array[: count * scale_data.PAIRS])
        hashes[count] = digest.hexdigest()
    return data, hashes
