"""Pretrain the whole predictor on generated experience, keeping test bodies out."""

from __future__ import annotations

import numpy as np

from .generate import generate
from .model import Adam, Predictor, examples

STEPS = 32
BATCH = 128
EPOCHS = 6


def pretrain(seed, episodes, *, randomized=True, vary_delay=False):
    # Independent streams keep the matched comparisons paired even as sampling changes.
    rng = np.random.default_rng([seed, 1])
    data = examples(*generate(rng, episodes, STEPS, randomized=randomized, vary_delay=vary_delay))
    model = Predictor(seed)
    optimizer = Adam(model, 0.002)
    shuffle = np.random.default_rng([seed, 2])
    for _ in range(EPOCHS):
        order = shuffle.permutation(len(data[0]))
        for offset in range(0, len(order), BATCH):
            rows = order[offset : offset + BATCH]
            optimizer.update(*(column[rows] for column in data))
    return model
