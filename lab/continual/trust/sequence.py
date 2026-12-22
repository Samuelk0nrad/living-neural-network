"""Learn how long evidence matters and how much of the live correction to use."""

import numpy as np

from . import spec

MARGINS = ("sequence-margin", "sequence-margin-pool")
CASES = ("sequence-value", "sequence-pool", "sequence-error", *MARGINS)
HIDDEN = 12
EPOCHS = 8
BATCH = 256
RATE = 0.003


def _features(history, menu):
    """Only completed actions and both pending forecasts are available here."""
    history = np.asarray(history, dtype=np.float64)
    menu = np.asarray(menu, dtype=np.float64)
    if history.shape != (len(menu), spec.PAST, len(spec.FIELDS)) or menu.shape[1:] != (spec.WIDTH, len(spec.COLUMNS)):
        raise ValueError("Unexpected history or command dimensions")
    valid = history[..., :1] != 0
    observed = np.where(valid, history[..., 1:], 0.0)
    errors = observed[..., :1] - observed[..., 1:5]
    signal = np.concatenate((observed[..., :1], errors), axis=2)
    mean = signal.sum(1, keepdims=True) / np.maximum(valid.sum(1, keepdims=True), 1)
    rows = np.concatenate((errors, observed[..., 5:7], (signal - mean) * valid), axis=2)

    offered = menu[..., 0] != 0
    count = offered.sum(1, keepdims=True)
    if (count == 0).any():
        raise ValueError("Every decision requires a valid command")
    steps = np.where(offered[..., None], menu[..., 1:], 0.0)
    prior = (steps[..., 0] + steps[..., 1]) * 0.5
    live = (steps[..., 2] + steps[..., 3]) * 0.5
    # Three spreads determine the covariance of the two sets of action scores.
    scores = np.stack((prior, live, live - prior), axis=2)
    delta = (scores - (scores.sum(1) / count)[:, None, :]) * offered[..., None]
    spread = np.sqrt((delta * delta).sum(1) / count)
    return rows, valid, spread, prior, live


def _initialize(seed, rows, valid, spread):
    rng = np.random.default_rng([seed, 10103])

    def matrix(a, b):
        return rng.standard_normal((a, b)) / np.sqrt(a)

    return {
        "row_scale": np.sqrt((rows * rows).sum((0, 1)) / max(1, valid.sum()) + 1e-12),
        "spread_scale": np.sqrt((spread * spread).mean(0) + 1e-12),
        "input": matrix(rows.shape[2], 2 * HIDDEN),
        "bias": np.repeat([0.0, -1.0], HIDDEN),
        "hidden": matrix(HIDDEN + spread.shape[1], HIDDEN),
        "offset": np.zeros(HIDDEN),
        "output": np.zeros(HIDDEN),
        "intercept": np.zeros(1),
    }


def _sigmoid(z, xp):
    return 0.5 + 0.5 * xp.tanh(0.5 * z)


def _logit(case, w, rows, valid, spread, *, xp=np):
    """Parallel evaluation of a normalized, gated recurrent average."""
    if case not in CASES:
        raise ValueError(f"Unknown sequence estimator: {case}")
    encoded = xp.asinh(rows / w["row_scale"]) @ w["input"] + w["bias"]
    values = xp.tanh(encoded[..., :HIDDEN])
    rate = _sigmoid(encoded[..., HIDDEN:], xp) * valid
    if not case.endswith("-pool"):
        # A fraction 1 - rate of each previous state survives the next observation.
        survival = xp.flip(xp.cumprod(xp.flip(1 - rate, (1,)), 1), (1,))
        rate = rate * xp.concatenate((survival[:, 1:], xp.ones_like(survival[:, :1])), 1)
    state = (rate * values).sum(1) / (rate.sum(1) + 1e-12)
    context = xp.concatenate((state, xp.asinh(spread / w["spread_scale"])), 1)
    # Keep one matrix multiply per visit, including when scored as a batch.
    h = xp.tanh((context[:, None, :] @ w["hidden"])[:, 0] + w["offset"])
    return (h * w["output"]).sum(1) + w["intercept"]


def weight(case, weights, history, menu):
    """One correction fraction per decision, shared across every proposed command."""
    rows, valid, spread, _, _ = _features(history, menu)
    return _sigmoid(_logit(case, weights, rows, valid, spread), np)


def scores(case, weights, history, menu):
    rows, valid, spread, prior, live = _features(history, menu)
    alpha = _sigmoid(_logit(case, weights, rows, valid, spread), np)[:, None]
    return (1 - alpha) * prior + alpha * live


def _intervals(prior, live, offered):
    """Find the open blend-logit interval on which each command wins.

    A command beats a rival at logit z if their prior difference p and
    corrected difference q satisfy p + exp(z) * q > 0. Isolated ties have
    zero probability under continuous noise. For duplicate lines the first
    offered command owns the interval, matching argmax.
    """
    count, width = prior.shape
    lower = np.empty_like(prior)
    upper = np.empty_like(prior)
    before = np.arange(width)[:, None] > np.arange(width)
    # Limit the working set of the pairwise comparison to a few MiB.
    for start in range(0, count, 512):
        s = slice(start, start + 512)
        p = prior[s, :, None] - prior[s, None, :]
        q = live[s, :, None] - live[s, None, :]
        rival = offered[s, None, :]
        dominates = (p <= 0) & (q <= 0) & ((p < 0) | (q < 0) | before)
        blocked = (~offered[s]) | (dominates & rival).any(2)
        lo = (p < 0) & (q > 0) & rival
        hi = (p > 0) & (q < 0) & rival
        # Log differences stay finite even when one margin is extremely small.
        cross = np.log(np.abs(p), out=np.zeros_like(p), where=lo | hi)
        cross -= np.log(np.abs(q), out=np.zeros_like(q), where=lo | hi)
        a = np.max(cross, axis=2, where=lo, initial=-np.inf)
        b = np.min(cross, axis=2, where=hi, initial=np.inf)
        reachable = (~blocked) & (a < b)
        lower[s] = np.where(reachable, a, 0.0)
        upper[s] = np.where(reachable, b, 0.0)
    return lower, upper


def _targets(case, prior, live, rewards, offered):
    if case == "sequence-error":
        size = np.maximum(1, offered.sum(axis=1, keepdims=True))
        return prior, live, np.where(offered, rewards, 0.0), offered / size
    lo, hi = _intervals(prior, live, offered)
    possible = lo < hi
    if case in MARGINS:
        # Walk the envelope of possible winners. A positive jump means the
        # corrected side of that boundary earned a larger measured reward.
        order = np.argsort(np.where(possible, lo, np.inf), axis=1)
        edge = np.take_along_axis(possible, order[:, 1:], axis=1)
        start = np.take_along_axis(lo, order[:, 1:], axis=1)
        values = np.take_along_axis(rewards, order, axis=1)
        return np.where(edge, start, 0.0), np.where(edge, np.diff(values, axis=1), 0.0)
    best = np.where(possible, rewards, -np.inf).max(axis=1, keepdims=True)
    return lo, hi, np.where(possible, best - rewards, 0.0)


def _loss(case, logit, targets, *, xp=np):
    z = logit[:, None]
    if case == "sequence-error":
        prior, live, rewards, mass = targets
        error = prior + _sigmoid(z, xp) * (live - prior) - rewards
        return (error**2 * mass).sum(1).mean()
    if case in MARGINS:
        boundary, jump = targets
        margin = xp.sign(jump) * (z - boundary)
        return (xp.abs(jump) * xp.logaddexp(xp.zeros_like(z), -margin)).sum(1).mean()
    # Adding unit logistic noise to z yields this exact probability for each
    # possible winner. No command sampling or arbitrary grid of blends.
    lo, hi, gap = targets
    probability = _sigmoid(hi - z, xp) - _sigmoid(lo - z, xp)
    return (probability * gap).sum(1).mean()


def fit(case, history, menu, rewards, *, seed, device="cpu"):
    """Fit the correction fraction. Only training needs Torch or simulator outcomes."""
    if case not in CASES or not len(history) or rewards.shape != menu.shape[:2]:
        raise ValueError("Expected a sequence case, nonempty decision menus and one reward per candidate")
    rows, valid, spread, prior, live = _features(history, menu)
    offered = menu[..., 0] != 0
    if not all(np.isfinite(a).all() for a in (rows, spread, prior, live, rewards[offered])):
        raise ValueError("Non-finite training data")

    import torch

    initial = _initialize(seed, rows, valid, spread)
    targets = _targets(case, prior, live, rewards, offered)
    options = {"dtype": torch.float32, "device": device}
    weights = {
        name: torch.tensor(a, **options, requires_grad=not name.endswith("_scale")) for name, a in initial.items()
    }
    data = [torch.tensor(a, **options) for a in (rows, valid, spread, *targets)]
    optimizer = torch.optim.Adam([p for p in weights.values() if p.requires_grad], lr=RATE, foreach=True)
    order = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        for index in torch.as_tensor(order.permutation(len(rows)), device=device).split(BATCH):
            x, mask, summary, *labels = [a.index_select(0, index) for a in data]
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(case, _logit(case, weights, x, mask, summary, xp=torch), labels, xp=torch)
            loss.backward()
            optimizer.step()
    result = {k: v.detach().cpu().double().numpy() for k, v in weights.items()}
    if not all(np.isfinite(a).all() for a in result.values()):
        raise FloatingPointError("Non-finite sequence weights")
    return result
