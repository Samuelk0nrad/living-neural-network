"""Prepare gradient-free parts of the two-step objective on generated visits."""

import numpy as np

from .. import goals, latency_training, rank_training, reached_branches
from ..data import LENGTH, SHAPES
from . import trust

EPISODES = 4096
MAX_WINDOW = 18


def changing_rewards(arrays, init, layout):
    """Hide goal jumps or drift. Assign the same physical time to both branches."""
    observations, actions, endpoints, original = arrays
    n, _, sensors = observations.shape
    if n % 4:
        raise ValueError("Expected complete quarters of episodes")
    rng = np.random.default_rng([init, 7302, layout])
    first, second, *_ = np.split(rng.permutation(n), 4)
    count = n // 4
    forks = rank_training.PREFIXES[:, None] + np.array([1, 2, 1, 2])
    time = np.concatenate((np.arange(1, LENGTH + 1), forks.ravel()))[None, :, None]
    shape = (count, 1, min(2, sensors))
    readings = np.concatenate((observations[:, 1:], endpoints.reshape(n, -1, sensors)), axis=1)
    result = original.copy()
    onset = rng.integers(4, LENGTH - 3, size=(count, 1, 1))
    jump = np.where(time <= onset, rng.uniform(-0.55, 0.55, shape), rng.uniform(-0.55, 0.55, shape))
    phase = rng.uniform(-np.pi, np.pi, shape)
    speed = rng.uniform(0.3, 3.0, shape)
    moving = rng.uniform(0.15, 0.55, shape) * np.sin(phase + 0.080 * time * speed)
    result[first] = goals._score(readings[first], jump)
    result[second] = goals._score(readings[second], moving)
    return observations, actions, endpoints, result


def visits(init, layout, n, *, varied):
    arrays = reached_branches.labelled(
        init, layout, n, 8, variant="future", ticks=4, delay_ticks=latency_training.delays(init, layout, n, "ends")
    )
    if varied:
        arrays = changing_rewards(arrays, init, layout)
    return rank_training.pack_branches(*arrays, MAX_WINDOW, zero=True)


def prepare(model, packed, actions, labels):
    """Freeze the predictions. No observed endpoint enters the confidence inputs."""
    n = len(actions)
    m, s = actions.shape[-1], labels.shape[-1] - 1
    split = m + s
    past = packed[:, -model.history - 1 : -1, :split]
    memory = packed[:, :-1, split:]
    valid = memory[..., -1]
    now = packed[:, -1, m:split]
    repeated = np.repeat(past, 2, axis=0)
    prefix = np.repeat(valid[:, -model.history :], 2, axis=0)
    plans = np.repeat(actions.reshape(2 * n, 1, m), 2, axis=1)
    motion = model.dynamics.rollout(repeated, plans, valid=prefix).cumsum(axis=1)
    proposed = now[:, None] + motion.reshape(n, 4, s)
    gain, _ = model._gain(past, s)
    base, x = trust.features(model, memory[..., :-2], gain[:, None])
    prior, y = trust.features(model, proposed, gain[:, None])
    gram = x @ x.swapaxes(-1, -2) + 1
    reward = memory[..., -2]
    query = y @ x.swapaxes(-1, -2)
    return {
        "base": base,
        "valid": valid,
        "reward": reward,
        "inputs": trust.tokens(base, reward, gram, valid),
        "gram": gram,
        "prior": prior,
        "query": query,
        "target": labels[..., -1].reshape(n, 4),
    }


def window(data, history):
    if not 1 <= history <= data["base"].shape[-1]:
        raise ValueError("Unavailable history")
    return {
        **{key: data[key][:, -history:] for key in ("base", "valid", "reward", "inputs")},
        "gram": data["gram"][:, -history:, -history:],
        "query": data["query"][..., -history:],
        "target": data["target"],
        "prior": data["prior"],
    }


def dataset(model, init, varied, *, episodes=EPISODES):
    batches = []
    if episodes % len(SHAPES):
        raise ValueError("Use full sets of channel layouts")
    for layout in range(len(SHAPES)):
        rows = visits(init, layout, episodes // len(SHAPES), varied=varied)
        for start in range(0, len(rows[0]), 512):
            batches.append(prepare(model, *(a[start : start + 512] for a in rows)))
    return {key: np.concatenate([r[key] for r in batches]) for key in batches[0]}


def predict(data, weights, mode, eye, *, xp=np):
    a = data
    confidence = trust.importance(a["inputs"], a["valid"], weights, mode, xp=xp)
    coeff, bias = trust.solve(a["base"], a["reward"], a["gram"], confidence, eye, xp=xp)
    return a["prior"] + (a["query"] @ coeff[..., None])[..., 0] + bias[..., None]


def loss(predicted, target):
    """The motion loss is constant because every parameter in its path is frozen."""
    error = predicted - target
    d = (error[..., :2] - error[..., 2:]).sum(-1) / 4
    return 0.5 * ((error**2).mean() + 60 * (d**2).mean())
