"""Generate matched, nested experience without reading the evaluation bodies."""

import numpy as np

from .core import transitions
from .worlds import FAMILIES, generate

SHAPES = ((1, 1), (2, 2), (4, 3), (6, 2))
LENGTH = 32


def with_reward(observation, rewards):
    """Reward is the last anonymous sensor to the predictor, initially zero."""
    signal = np.pad(rewards, ((0, 0), (1, 0)))
    return np.concatenate((observation, signal[:, :, None]), axis=2)


def datasets(
    seed, episodes, *, history=8, shapes=((2, 2),), rich=True, varied=True, pool=None, reward=False, prepare=None
):
    """Keep family blocks and RNG streams identical across paired comparisons."""
    stride = len(FAMILIES) * len(shapes)
    pool = episodes if pool is None else pool
    if episodes <= 0 or pool < episodes or episodes % stride or pool % stride:
        raise ValueError(f"Expected nested positive budgets divisible by {stride}")
    result = []
    for shape_id, (sensors, motors) in enumerate(shapes):
        blocks = []
        for slot, family in enumerate(FAMILIES):
            rng = np.random.default_rng([seed, 30, shape_id, slot])
            obs, actions, scores = generate(
                rng,
                pool // stride,
                LENGTH,
                family=family if rich else "slide",
                randomized=varied,
                sensors=sensors,
                motors=motors,
            )
            if reward and prepare is None:
                obs = with_reward(obs, scores)
            n = episodes // stride
            blocks.append((obs[:n], actions[:n], scores[:n]))
        joined = [np.concatenate(parts) for parts in zip(*blocks, strict=True)]
        result.append(prepare(*joined, history) if prepare else transitions(*joined[:2], history))
    return result
