"""Learn the value of exchanging the prior's favorite command for the correction's."""

from itertools import pairwise

import numpy as np

from . import spec

CASES = ("switch-value", "switch-win", "switch-nohistory")
EPOCHS, BATCH, RATE = 8, 256, 0.003
HIDDEN = (20, 12)


def _past(history):
    """Summarize forecasts made before each completed command, including the latest error."""
    valid = history[:, :, :1] > 0
    h = np.where(valid, history[:, :, 1:], 0.0)
    count = valid.sum(1)
    # Keep both the forecast error and the error on the actual next readings.
    # The latter uses the old fit and therefore does not include motion error.
    x = np.concatenate((h[:, :, :1], h[:, :, :1] - h[:, :, 1:5], h[:, :, 5:]), axis=2)
    mean = x.sum(1) / np.maximum(count, 1)
    centered = (x - mean[:, None]) * valid
    spread = np.sqrt((centered**2).sum(1) / np.maximum(count, 1))
    consecutive = valid[:, 1:] & valid[:, :-1]
    change = (h[:, 1:] - h[:, :-1]) * consecutive
    power = (change**2).sum(1)
    rms = np.sqrt(power / np.maximum(consecutive.sum(1), 1))
    # How much did predicted and reported rewards move together?
    product = (change[:, :, :1] * change[:, :, 1:5]).sum(1)
    norm = np.sqrt(power[:, :1] * power[:, 1:5])
    agreement = product / np.where(norm > 0, norm, 1.0)
    return np.concatenate((count, mean, spread, x[:, -1], rms, agreement), axis=1)


def _inputs(case, history, menu):
    if case not in CASES:
        raise ValueError(f"Unknown switch estimator {case!r}")
    history = np.asarray(history, dtype=np.float64)
    menu = np.asarray(menu, dtype=np.float64)
    n = len(menu)
    if history.shape != (n, spec.PAST, len(spec.FIELDS)) or menu.shape != (n, spec.WIDTH, len(spec.COLUMNS)):
        raise ValueError("Unexpected history or command dimensions")
    valid = menu[:, :, :1] > 0
    count = valid.sum(1)
    if (count == 0).any():
        raise ValueError("Every decision requires a valid command")
    steps = np.where(valid, menu[:, :, 1:], 0.0)
    if not np.isfinite(steps).all():
        raise ValueError("Non-finite command scores")
    values = (steps[:, :, ::2] + steps[:, :, 1::2]) * 0.5
    mean = values.sum(1) / count
    centered = (values - mean[:, None]) * valid
    spread = np.sqrt((centered**2).sum(1) / count)
    diff = centered[:, :, 1:] - centered[:, :, :1]
    disagreement = np.sqrt((diff**2).sum(1) / count)

    # Mean over tied leaders makes the features independent of command order.
    # The actual decision still uses argmax's first-index convention.
    best = np.where(valid, values, -np.inf).max(1)
    leaders = valid & (values == best[:, None])
    mass = leaders / leaders.sum(1, keepdims=True)
    contrast = ((mass[:, :, 1:] - mass[:, :, :1]) * steps).sum(1)
    # Invalid commands can never be the runner-up. A singleton has zero margin.
    ranked = np.where(valid, values, values.min(1, keepdims=True))
    margin = np.where(count > 1, best - np.partition(ranked, -2, axis=1)[:, -2], 0.0)

    past = _past(np.zeros_like(history) if case == "switch-nohistory" else history)
    x = np.concatenate((past, mean, spread, disagreement, best - mean, contrast, margin), axis=1)
    return x, values, leaders


def _forward(x, w, *, xp=np):
    h = xp.tanh(x @ w["w1"] + w["b1"])
    h = xp.tanh(h @ w["w2"] + w["b2"])
    return (h @ w["w3"] + w["b3"])[:, 0]


def _initial(rng, inputs):
    widths = (inputs, *HIDDEN, 1)
    weights = {}
    for i, (a, b) in enumerate(pairwise(widths), 1):
        scale = np.sqrt(6.0 / (a + b))
        weights[f"w{i}"] = rng.uniform(-scale, scale, size=(a, b)) if b > 1 else np.zeros((a, b))
        weights[f"b{i}"] = np.zeros(b)
    return weights


def _difference(leaders, rewards):
    """Only these two chosen commands' outcomes can affect the supervised label."""
    i, j = leaders.argmax(1).T
    k = np.arange(len(leaders))
    return rewards[k, j] - rewards[k, i]


def fit(case, history, menu, rewards, *, seed, device="cpu"):
    """Train on paired simulator outcomes. Accepts either held or replanned reward labels."""
    import torch

    rewards = np.asarray(rewards, dtype=np.float64)
    if len(menu) == 0 or rewards.shape != menu.shape[:2]:
        raise ValueError("Expected one reward per candidate and at least one decision")
    x, _, leaders = _inputs(case, history, menu)
    y = _difference(leaders, rewards)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite training inputs or outcomes")
    mean, std = x.mean(0), x.std(0)
    scale = np.where(std > 1e-10, std, 1.0)
    x = np.arcsinh((x - mean) / scale)
    if case == "switch-win":
        unit = 1.0
        y = 0.5 + 0.5 * np.sign(y)
        objective = torch.nn.functional.binary_cross_entropy_with_logits
    else:
        unit = float(np.sqrt(np.mean(y**2))) or 1.0
        y = y / unit
        objective = torch.nn.functional.mse_loss

    initial = _initial(np.random.default_rng([seed, 10043]), x.shape[1])
    rng = np.random.default_rng(seed)
    options = {"dtype": torch.float32, "device": device}
    weights = {k: torch.tensor(a, **options, requires_grad=True) for k, a in initial.items()}
    optimizer = torch.optim.Adam(weights.values(), lr=RATE)
    inputs, labels = torch.tensor(x, **options), torch.tensor(y, **options)
    for _ in range(EPOCHS):
        order = torch.tensor(rng.permutation(len(x)), device=device)
        for indices in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(_forward(inputs[indices], weights, xp=torch), labels[indices])
            loss.backward()
            optimizer.step()

    result = {k: a.detach().cpu().double().numpy() for k, a in weights.items()}
    result.update(mean=mean, scale=scale, unit=np.array([unit]))
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("Non-finite fitted switch estimator")
    return result


def _decision(case, weights, history, menu):
    x, values, _ = _inputs(case, history, menu)
    x = np.arcsinh((x - weights["mean"]) / weights["scale"])
    return _forward(x, weights) * weights["unit"], values


def uses_live(case, weights, history, menu):
    """Expose the choice of forecast even if both would choose the same command."""
    return _decision(case, weights, history, menu)[0] > 0


def scores(case, weights, history, menu):
    """Return one of the two unmodified score vectors. The caller masks padded commands."""
    delta, values = _decision(case, weights, history, menu)
    return np.where(delta[:, None] > 0, values[:, :, 1], values[:, :, 0])
