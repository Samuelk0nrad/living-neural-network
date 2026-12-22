"""Fit the relative value of commands using only the two existing forecasts at decision time."""

import numpy as np

from . import spec

ADDITIVE = ("relative-residual", "relative-direction")
CASES = ("relative-shared", "relative-action", "relative-regret", "relative-regret-shared", *ADDITIVE)
SHARED = ("relative-shared", "relative-regret-shared")
REGRET = ("relative-regret", "relative-regret-shared", *ADDITIVE)
WIDTH = 16
EPOCHS = 8
BATCH = 256
RATE = 0.003
EPS = 1e-6


def _inputs(history, menu):
    """Keep row order out of the features. Subtract offsets before combining the forecasts."""
    history = np.asarray(history, dtype=np.float64)
    menu = np.asarray(menu, dtype=np.float64)
    if history.shape != (len(menu), spec.PAST, len(spec.FIELDS)) or menu.shape[1:] != (spec.WIDTH, len(spec.COLUMNS)):
        raise ValueError("Expected 16 completed observations and a padded menu of 21 commands per decision")
    valid = menu[..., 0]
    count = valid.sum(1, keepdims=True)
    if (count < 1).any():
        raise ValueError("Every decision requires at least one command")
    seen = history[..., :1]
    n = np.maximum(1, seen.sum(1))
    # A row contains the realized reward, errors of both forecasts at the
    # predicted and actual endpoints, motion error and predicted step size.
    h = np.where(seen, history[..., 1:], 0.0)
    h[..., 1:5] -= h[..., :1]
    mean = h.sum(1) / n
    spread = np.sqrt(((h - mean[:, None]) ** 2 * seen).sum(1) / n)
    mask = valid[..., None]
    local = np.where(mask, menu[..., 1:], 0.0)
    local -= mask * (local.sum(1) / count)[:, None]
    prior = 0.5 * (local[..., 0] + local[..., 1])
    live = 0.5 * (local[..., 2] + local[..., 3])
    scale = np.maximum(EPS, np.sqrt((local**2).sum(1) / count))
    local /= scale[:, None]
    agreement = (local[..., :2] * local[..., 2:]).sum(1) / count
    context = np.concatenate((mean, spread, h[:, -1], np.log(scale), agreement), axis=1)
    return context, local, prior, live, valid


def _init(seed, context):
    rng = np.random.default_rng([seed, 1031])

    def matrix(rows, cols):
        limit = np.sqrt(6 / (rows + cols))
        return rng.uniform(-limit, limit, (rows, cols))

    return {
        "context": matrix(context, WIDTH),
        "bias": np.zeros(WIDTH),
        "mix": matrix(WIDTH, WIDTH),
        "command": matrix(4, WIDTH),
        "offset": np.zeros(WIDTH),
        "readout": matrix(WIDTH, 1),
        "intercept": np.zeros(1),
    }


def _parts(case, weights, context, local, prior, live, valid, xp):
    """Use exactly the same computation for training tensors and deployed NumPy arrays."""
    # Keep one vector product per visit even in a batch. This avoids
    # switching between matrix and vector reductions in NumPy.
    evidence = xp.tanh(context[:, None, :] @ weights["context"] + weights["bias"])
    shared = evidence @ weights["mix"] + weights["offset"]
    hidden = xp.tanh(shared + local @ weights["command"])
    logits = (hidden @ weights["readout"])[..., 0] + weights["intercept"]
    if case in SHARED:
        logits = ((logits * valid).sum(1) / valid.sum(1))[:, None]
    elif case not in CASES:
        raise ValueError("Unknown relative scoring method")
    fraction = 0.5 + 0.5 * xp.tanh(logits * 0.5)
    if case not in ADDITIVE:
        return fraction, 0.0
    # Match the total squared bounds per menu. A common residual scale
    # permits changing an action on which the two forecasts agree.
    scale = live - prior
    if case == "relative-residual":
        scale = xp.sqrt((scale**2).sum(1) / valid.sum(1))[:, None]
    return fraction, scale * valid * xp.tanh((hidden @ weights["residual"])[..., 0])


def _apply(case, weights, history, menu):
    context, local, prior, live, valid = _inputs(history, menu)
    context = (context - weights["mean"]) / weights["scale"]
    fraction, term = _parts(case, weights, context, local, prior, live, valid, np)
    return prior, live, fraction, term


def components(case, weights, history, menu):
    """Return one correction fraction and additive term per column, including padded placeholders."""
    prior, _, fraction, term = _apply(case, weights, history, menu)
    return np.broadcast_to(fraction, prior.shape), np.broadcast_to(term, prior.shape)


def fractions(case, weights, history, menu):
    """Return just the underlying blend. The two follow-ups add a further term."""
    return components(case, weights, history, menu)[0]


def scores(case, weights, history, menu):
    """Return one score per command. The caller excludes padding before argmax."""
    prior, live, fraction, term = _apply(case, weights, history, menu)
    return prior + fraction * (live - prior) + term


def _loss(torch, case, predicted, measured, prior, live, valid):
    """Compare every pair of valid commands, giving each menu equal weight."""
    n = valid.sum(1)
    if case in REGRET:
        # A misordered pair costs the reward difference between its commands.
        # Use the frozen forecasts' common RMS as a score unit for this menu.
        unit = ((prior.square() + live.square()).sum(1) / (2 * n)).sqrt().clamp_min(EPS)
        z = predicted / unit[:, None]
        gap = (measured[:, :, None] - measured[:, None, :]).clamp_min(0)
        cost = gap * torch.nn.functional.softplus(z[:, None, :] - z[:, :, None])
        total = (cost * valid[:, None, :] * valid[:, :, None]).sum((1, 2))
        return (2 * total / (n * (n - 1)).clamp_min(1)).mean()
    # The mean of squared pair differences reduces to centered squared
    # error times 2 n / (n - 1). Single-command menus have no pairs.
    error = predicted - measured
    centered = error - ((error * valid).sum(1) / n)[:, None]
    return (2 * (centered.square() * valid).sum(1) / (n - 1).clamp_min(1)).mean()


def fit(case, history, menu, rewards, *, seed, device="cpu"):
    """Fit one treatment with the same initial weights, batches and updates as its controls."""
    if case not in CASES:
        raise ValueError("Unknown relative scoring method")
    context, local, prior, live, valid = _inputs(history, menu)
    if not len(context) or rewards.shape != valid.shape:
        raise ValueError("Expected one measured reward per menu entry")
    target = np.where(valid, rewards, 0.0)
    if not all(np.isfinite(x).all() for x in (context, local, prior, live, valid, target)):
        raise ValueError("Training data must be finite")
    import torch

    mean = context.mean(0)
    scale = np.maximum(context.std(0), EPS)
    context = (context - mean) / scale

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    data = [tensor(x) for x in (context, local, prior, live, valid, target)]
    initial = _init(seed, context.shape[1])
    if case in ADDITIVE:
        initial["residual"] = np.zeros((WIDTH, 1))
    weights = {k: tensor(v).requires_grad_() for k, v in initial.items()}
    optimizer = torch.optim.Adam(weights.values(), lr=RATE)
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        order = torch.as_tensor(rng.permutation(len(context)), device=device)
        for rows in order.split(BATCH):
            batch, actions, p, q, mask, y = (v.index_select(0, rows) for v in data)
            fraction, term = _parts(case, weights, batch, actions, p, q, mask, torch)
            predicted = p + fraction * (q - p) + term
            loss = _loss(torch, case, predicted, y, p, q, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    learned = {k: v.detach().cpu().numpy().astype(float) for k, v in weights.items()}
    if not all(np.isfinite(x).all() for x in learned.values()):
        raise ValueError("Nonfinite relative score weights")
    return {**learned, "mean": mean, "scale": scale}
