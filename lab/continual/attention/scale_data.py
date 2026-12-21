"""Nested blocks of fresh generated worlds and the original optimizer's exact shuffle."""

import numpy as np

from ..data import LENGTH, SHAPES
from ..rank_training import STRIDE
from . import streams

EPISODES = 1024  # per layout and block
PAIRS = EPISODES * (LENGTH // STRIDE)


def block_seed(init, block):
    """Preserve the first seed and address other streams without generating earlier blocks."""
    init = streams._integer(init, "init", 0)
    block = streams._integer(block, "block", 0)
    if block == 0:
        return init
    sequence = np.random.SeedSequence(init, spawn_key=(block,))
    # The upper part keeps block seeds distinct within this fit even if random
    # low words collide. The original simulator already separates layouts.
    return ((init + block) << 64) | int(sequence.generate_state(1, dtype=np.uint64)[0])


def blocks(init, layout, *, start=0, count=1, history=8):
    """Yield one layout's packed arrays per block, always in increasing block order."""
    start = streams._integer(start, "start", 0)
    count = streams._integer(count, "count")
    history = streams._integer(history, "history")
    for block in range(start, start + count):
        seed = block_seed(init, block)
        yield streams.pack(streams.labelled(seed, layout, EPISODES, LENGTH), history)


def dataset(init, layout, count, history=8):
    """Concatenate full blocks with one allocation per output array."""
    count = streams._integer(count, "count")
    parts = blocks(init, layout, count=count, history=history)
    if count == 1:
        return next(parts)
    output = None
    for i, part in enumerate(parts):
        if output is None:
            output = tuple(np.empty((count * PAIRS, *a.shape[1:]), dtype=a.dtype) for a in part)
        for dest, array in zip(output, part, strict=True):
            dest[i * PAIRS : (i + 1) * PAIRS] = array
    return output


def schedule(init, blocks, passes, batch):
    """Yield (layout, local row indices) in core.train order, including partial final batches."""
    init = streams._integer(init, "init", 0)
    rows = PAIRS * streams._integer(blocks, "blocks")
    passes = streams._integer(passes, "passes")
    batch = streams._integer(batch, "batch")
    rng = np.random.default_rng([init, 2])
    for _ in range(passes):
        batches = []
        for layout in range(len(SHAPES)):
            order = rng.permutation(rows)
            batches.extend((layout, order[start : start + batch]) for start in range(0, rows, batch))
        rng.shuffle(batches)
        yield from batches
