"""Generate bounded continuous commands from completed outcomes and anonymous motor histories."""

import numpy as np

from ..trust import spec

CASES = ("direct-imitate", "direct-cover", "direct-value", "direct-select", "direct-static")
SELECTION = ("direct-select", "direct-static")
WIDTH = 16
EPOCHS = 8
BATCH = 256
RATE = 0.003
SAMPLES = 10
STREAM = 11131


def _inputs(history, commands):
    n = len(history)
    if n < 1 or history.shape != (n, spec.PAST, len(spec.FIELDS)) or commands.ndim != 3:
        raise ValueError("Expected a batch of completed 16-row histories")
    if commands.shape[:2] != history.shape[:2] or commands.shape[2] < 1:
        raise ValueError("Commands must align with completed history rows")
    valid = history[..., :1]
    if not ((valid == 0) | (valid == 1)).all():
        raise ValueError("History validity must be binary")
    h = np.where(valid, history, 0.0).astype(float, copy=False)
    u = np.where(valid, commands, 0.0).astype(float, copy=False)
    if not np.isfinite(h).all() or not (np.abs(u) <= 1).all():
        raise ValueError("Expected finite history and bounded commands")
    return h.reshape(n, 1, -1), u.swapaxes(1, 2)


def _init(seed, width=WIDTH):
    if not isinstance(width, int) or width <= 0:
        raise ValueError("Generator width must be a positive integer")
    rng = np.random.default_rng([STREAM, seed])

    def matrix(rows, cols):
        return rng.uniform(-np.sqrt(6 / (rows + cols)), np.sqrt(6 / (rows + cols)), (rows, cols))

    return {
        "trace": matrix(spec.PAST, width),
        "context": matrix(spec.PAST * len(spec.FIELDS), width),
        "local": matrix(width, width),
        "pool": matrix(width, width),
        "bias": np.zeros(width),
        "direction": matrix(width, 1) * 0.1,
        "spread": matrix(width, 1) * 0.1,
        "offset": np.ones(1),
    }


def _generate(weights, history, commands, noise, xp):
    """Use a shared odd motor path and sign-invariant gates for both training and deployment."""
    trace = xp.tanh(commands @ weights["trace"])
    energy = trace * trace
    shared = history @ weights["context"] + energy.mean(1, keepdims=True) @ weights["pool"]
    gate = xp.tanh(shared + energy @ weights["local"] + weights["bias"])
    center = ((gate * trace) @ weights["direction"])[..., 0]
    spread = (gate @ weights["spread"] + weights["offset"])[..., 0]
    scale = xp.logaddexp(spread, spread * 0)
    return xp.tanh(center[:, None, :] + noise * scale[:, None, :])


def propose(case, weights, history, commands, noise):
    """One direct pass. No probes, forecast calls or evaluation outcomes enter this function."""
    if case not in CASES:
        raise ValueError("Unknown direct generator")
    h, u = _inputs(history, commands)
    if noise.ndim != 3 or noise.shape[::2] != u.shape[:2] or noise.shape[1] < 1:
        raise ValueError("Expected noise of shape (visits, options, motors)")
    if not (np.abs(noise) <= 1).all():
        raise ValueError("Expected finite uniform noise in [-1, 1]")
    if case == "direct-static":
        h, u = np.zeros_like(h), np.zeros_like(u)
    norm = (h - weights["mean"]) / weights["scale"]
    outputs = _generate(weights, norm, u, noise, np)
    if not np.isfinite(outputs).all():
        raise ValueError("Nonfinite generated commands")
    return outputs


def _loss(torch, case, generated, actions, returns, scores=None):
    """Keep the simulator out of inference. Only the training criterion changes."""
    if case in ("direct-imitate", "direct-cover"):
        winner = returns.argmax(1)
        target = actions[torch.arange(len(actions), device=actions.device), winner]
        errors = ((generated - target[:, None]) ** 2).mean(-1)
        return errors.mean() if case == "direct-imitate" else errors.amin(1).mean()
    if case != "direct-value" and case not in SELECTION:
        raise ValueError("Unknown direct generator")
    # Smooth the measured response surface with a neighborhood that grows with motor count.
    # This surrogate only approximates the reward at an unseen continuous command.
    bandwidth = (3.0 / actions.shape[1]) ** (2.0 / actions.shape[2])
    distance = ((generated[:, :, None] - actions[:, None]) ** 2).mean(-1)
    kernel = torch.softmax(-distance / bandwidth, dim=-1)
    centered = returns - returns.mean(1, keepdim=True)
    estimated = (kernel * centered[:, None]).sum(-1)
    if case == "direct-value":
        return -estimated.amax(1).mean()
    if scores is None or scores.shape != returns.shape or scores.shape[1] < 9:
        raise ValueError("Selection training needs all forecasts including the probe prefix")
    # Include the nine unchanged alternatives. A great option has little effect if the
    # frozen scorer overlooks it. Scores use the common training menu as an approximation.
    rank = (kernel * scores[:, None]).sum(-1)
    mixed = torch.cat((scores[:, :9], rank), 1)
    target = torch.cat((centered[:, :9], estimated), 1)
    unit = scores.square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    return -(torch.softmax(4 * mixed / unit, dim=1) * target).sum(1).mean()


def _training_block(block):
    h, u = _inputs(block["history"], block["commands"])
    a, y = block["actions"], block["returns"]
    if a.ndim != 3 or a.shape[::2] != u.shape[:2] or a.shape[1] < 2 or y.shape != a.shape[:2]:
        raise ValueError("Expected one measured return per candidate")
    if not (np.abs(a) <= 1).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite or out-of-range training data")
    return h, u, a, y


def batches(seed, lengths, motors, *, epochs=None):
    """Shuffle natural-width batches, then draw the same proposal noise for each learner."""
    if not lengths or len(lengths) != len(motors) or min(lengths) < 1 or min(motors) < 1:
        raise ValueError("Each block needs a positive length and a motor count")
    if epochs is not None and (not isinstance(epochs, int) or epochs <= 0):
        raise ValueError("Pass count must be a positive integer")
    rng = np.random.default_rng([seed, STREAM, 1])
    for _ in range(EPOCHS if epochs is None else epochs):
        order = []
        for i, size in enumerate(lengths):
            permutation = rng.permutation(size)
            for start in range(0, size, BATCH):
                order.append((i, permutation[start : start + BATCH]))
        for index in rng.permutation(len(order)):
            i, rows = order[index]
            yield i, rows, rng.uniform(-1, 1, (len(rows), SAMPLES, motors[i]))


def _scores(block, seed):
    from . import policy
    from . import spec as study

    f = block["wide_forecasts"]
    if f.shape != (*block["returns"].shape, 4) or not np.isfinite(f).all():
        raise ValueError("Expected two prior and two corrected forecasts for every measured option")
    if not np.array_equal(block["actions"][:, :9], block["probes"]):
        raise ValueError("The nine common commands must lead the menu")
    rank, _ = study.rank(seed)
    return policy.ranked(rank.rule, block["history"], f)


def fit(case, blocks, *, seed, device="cpu", width=WIDTH, epochs=None):
    """Match initialization, training rows, order and random draws across objectives."""
    if case not in CASES or not blocks:
        raise ValueError("Expected registered method and nonempty training set")
    import torch

    prepared = [_training_block(block) for block in blocks]
    if case == "direct-static":
        prepared = [(np.zeros_like(h), np.zeros_like(u), a, y) for h, u, a, y in prepared]
    history = np.concatenate([h for h, *_ in prepared])
    mean = history.mean(0)
    scale = np.maximum(0.01, history.std(0))

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    data = [(tensor((h - mean) / scale), tensor(u), tensor(a), tensor(y)) for h, u, a, y in prepared]
    weights = {k: tensor(v).requires_grad_() for k, v in _init(seed, width).items()}
    optimizer = torch.optim.Adam(weights.values(), lr=RATE)
    scores = [tensor(_scores(block, seed)) for block in blocks] if case in SELECTION else None
    for i, rows, noise in batches(seed, [len(b[0]) for b in data], [b[1].shape[1] for b in data], epochs=epochs):
        indices = torch.as_tensor(rows, device=device)
        h, u, a, y = (v.index_select(0, indices) for v in data[i])
        s = scores[i].index_select(0, indices) if scores is not None else None
        generated = _generate(weights, h, u, tensor(noise), torch)
        loss = _loss(torch, case, generated, a, y, s)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    learned = {k: v.detach().cpu().numpy().astype(float) for k, v in weights.items()}
    if not all(np.isfinite(v).all() for v in learned.values()):
        raise ValueError("Nonfinite fitted generator")
    return {**learned, "mean": mean, "scale": scale}
