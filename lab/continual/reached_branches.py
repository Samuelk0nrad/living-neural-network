"""Train two alternative futures against one goal sampled from an experienced path."""

import numpy as np

from . import balanced, diverse_training, rank_training
from .core import train
from .data import LENGTH, SHAPES
from .goals import shifted_examples
from .worlds import FAMILIES, TICKS


def labelled(
    init,
    shape_id,
    episodes,
    history,
    *,
    variant,
    zero=True,
    hidden_fraction=0.0,
    horizon=2,
    continuation="zero",
    ticks=TICKS,
    delay_ticks=None,
    batch_factory=rank_training.Batch,
    commands=None,
):
    """Apply the same synthetic reward rule to real observations and all forks."""
    if variant not in ("future", "future-wide", "future-view", "future-view-wide"):
        raise ValueError(f"Unknown training relabeling {variant}")
    shapes = diverse_training.WIDE if variant.endswith("wide") else SHAPES
    if episodes < len(FAMILIES) or episodes % len(FAMILIES):
        raise ValueError("Use the same positive number of episodes per family")
    if delay_ticks is not None and np.shape(delay_ticks) != (episodes,):
        raise ValueError("Expected a delay for every episode")
    delays = [None] * len(FAMILIES) if delay_ticks is None else np.split(delay_ticks, len(FAMILIES))
    streams = [
        rank_training.collect(
            init,
            shape_id,
            slot,
            episodes // len(FAMILIES),
            zero=zero,
            shapes=shapes,
            horizon=horizon,
            continuation=continuation,
            ticks=ticks,
            delay_ticks=delays[slot],
            batch_factory=batch_factory,
            commands=commands,
        )
        for slot in range(len(FAMILIES))
    ]
    observations, actions, endpoints = (np.concatenate(col) for col in zip(*streams, strict=True))
    sensors = observations.shape[-1]
    raw = np.concatenate((observations, endpoints.reshape(episodes, -1, sensors)), axis=1)
    rng = np.random.default_rng([init, 940, sensors, actions.shape[-1]])
    relabel = shifted_examples(lambda x, u, r, h: r, init)
    old = relabel(raw, actions, np.empty((episodes, raw.shape[1] - 1)), history)
    # Choose the anchor on the original path only. Transform every endpoint
    # with the same draw. The other branch never enters the observed history.
    readings, rewards = diverse_training._relabel(
        rng, variant, raw, old, trajectory_length=LENGTH, hidden_fraction=hidden_fraction
    )
    return readings[:, : LENGTH + 1], actions, readings[:, LENGTH + 1 :].reshape(endpoints.shape), rewards


def dataset(init, shape_id, episodes, history, *, variant, zero=True, hidden_fraction=0.0):
    arrays = labelled(init, shape_id, episodes, history, variant=variant, zero=zero, hidden_fraction=hidden_fraction)
    return rank_training.pack_branches(*arrays, history, zero=zero)


def fit(init, variant="future", *, strength=60.0, zero=True, episodes=4096, epochs=8, width=48, hidden_fraction=0.0):
    if episodes < len(SHAPES) or episodes % len(SHAPES):
        raise ValueError("Use equal numbers of episodes for each layout")
    model = balanced.BalancedProbe(init, "motion", True, width=width)
    data = [
        dataset(
            init, i, episodes // len(SHAPES), model.history, variant=variant, zero=zero, hidden_fraction=hidden_fraction
        )
        for i in range(len(SHAPES))
    ]
    steps = train(rank_training.RankLoss(model, strength), data, init, epochs=epochs, batch=32)
    return model, steps
