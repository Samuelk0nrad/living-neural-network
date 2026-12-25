"""Generate a continuous refinement from probes, frozen forecasts and completed motor histories."""

import numpy as np

from ..trust import spec

PRIMARY = ("hybrid-cover", "hybrid-energy", "hybrid-utility")
CASES = (*PRIMARY, "hybrid-static")
STREAM = 11143
WIDTH = 24
EPOCHS = 8
BATCH = 256
SAMPLES = 10
RATE = 0.003
PROBES = 9
SEARCH = 65


def _inputs(history, commands, probes, forecasts, probe_scores, *, blank=False):
    """Signed features reverse with a motor. All other features are invariant to that sign."""
    n = len(history)
    if n < 1 or history.shape != (n, spec.PAST, len(spec.FIELDS)) or commands.ndim != 3:
        raise ValueError("Expected complete history batches")
    motors = commands.shape[-1]
    if motors < 1 or commands.shape[:2] != history.shape[:2] or probes.shape != (n, PROBES, motors):
        raise ValueError("Expected nine probes and matched motor histories")
    if forecasts.shape != (n, PROBES, 4) or probe_scores.shape != (n, PROBES):
        raise ValueError("Each probe needs four forecasts and one score")
    if blank:
        history, commands = np.zeros_like(history), np.zeros_like(commands)
    mask = history[..., :1]
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError("History validity must be binary")
    h = np.where(mask, history[..., 1:], 0.0).astype(float, copy=False)
    u = np.where(mask, commands, 0.0)
    if not (np.abs(u) <= 1).all() or not (np.abs(probes) <= 1).all():
        raise ValueError("Expected bounded motor commands")
    if not all(np.isfinite(v).all() for v in (h, forecasts, probe_scores)):
        raise ValueError("Invalid completed record or predicted reward")

    # Covariation with each signal provides a direction per motor independently
    # of probe order. Exchanging or reversing any motors leaves the rule intact.
    outcomes = np.concatenate((forecasts, probe_scores[..., None]), axis=2)
    centered = outcomes - outcomes.mean(1, keepdims=True)
    spread = np.sqrt((centered**2).mean(1, keepdims=True))
    direction = probes.swapaxes(1, 2) @ (centered / spread.clip(min=1e-6)) / PROBES
    top = (probe_scores == probe_scores.max(1, keepdims=True))[..., None]
    anchor = (probes * top).sum(1) / top.sum(1)
    count = mask.sum(1).clip(min=1)
    h[..., 1:5] -= h[..., :1]
    mean = h.sum(1) / count
    error = (h - mean[:, None]) * mask
    deviation = np.sqrt((error**2).sum(1) / count)
    trace = u.swapaxes(1, 2) @ (error / deviation[:, None].clip(min=1e-6)) / count[:, None]
    signed = np.concatenate((anchor[..., None], direction, trace, u[:, -1:, :].swapaxes(1, 2)), axis=2)
    # Pool across anonymous motor channels. Raw spread and recent forecast errors
    # tell the learner when a strong apparent direction has very little support.
    shared = np.concatenate((np.sqrt((signed**2).mean(1)), np.log1p(spread[:, 0]), mean, deviation, h[:, -1]), axis=1)
    return signed, shared


def _init(seed, local_width, shared_width, *, width=WIDTH):
    rng = np.random.default_rng([seed, STREAM])

    def matrix(rows, cols):
        limit = np.sqrt(6 / (rows + cols))
        return rng.uniform(-limit, limit, (rows, cols))

    return {
        "motor": matrix(local_width, width),
        "context": matrix(shared_width, width),
        "bias": np.zeros(width),
        "mix": matrix(width, width),
        "offset": np.zeros(width),
        "out": 0.1 * matrix(width, 2),
        "spread": np.ones(1),
    }


def _generate(weights, signed, context, noise, xp):
    """Apply one learned update to the best probe, sharing all weights across motors."""
    local = signed @ weights["motor"]
    state = context[:, None] @ weights["context"] + weights["bias"]

    def evaluate(inputs):
        x = xp.tanh(inputs)
        return xp.tanh(x @ weights["mix"] + weights["offset"]) @ weights["out"]

    left, right = evaluate(state + local), evaluate(state - local)
    # Symmetrize the residual as an odd function and scale as an even one.
    center = signed[..., 0] + (left[..., 0] - right[..., 0]) / 2
    raw = weights["spread"] + (left[..., 1] + right[..., 1]) / 2
    width = xp.logaddexp(raw, raw * 0)
    return xp.tanh(center[:, None] + noise * width[:, None])


def propose(case, weights, history, commands, probes, forecasts, probe_scores, noise):
    """Deployment receives nine forecasts. No training target or live simulator is needed."""
    if case not in CASES:
        raise ValueError("Unknown hybrid generator")
    signed, shared = _inputs(history, commands, probes, forecasts, probe_scores, blank=case == "hybrid-static")
    if noise.ndim != 3 or noise.shape[::2] != signed.shape[:2] or noise.shape[1] < 1 or not (np.abs(noise) <= 1).all():
        raise ValueError("Expected bounded noise for every motor of each new proposal")
    norm = (shared - weights["mean"]) / weights["scale"]
    commands = _generate(weights, signed, norm, noise, np)
    if not np.isfinite(commands).all():
        raise ValueError("Nonfinite generated commands")
    return commands


def _proxy(forecasts, probe_scores):
    """Approximate the frozen ranker's preferred blend from the nine probes, for training only."""
    z = forecasts - forecasts[:, :PROBES].mean(1, keepdims=True)
    initial, corrected = z[..., :2].mean(2), z[..., 2:].mean(2)
    dx = (corrected - initial)[:, :PROBES]
    dy = probe_scores - initial[:, :PROBES]
    alpha = (dy * dx).sum(1) / (dx**2).sum(1).clip(min=1e-12)
    estimate = initial + alpha[:, None].clip(0, 1) * (corrected - initial)
    return estimate / estimate.std(1, keepdims=True).clip(min=1e-6)


def _prepare(block, case):
    inputs = ("history", "commands", "probes", "forecasts", "probe_scores")
    signed, shared = _inputs(*(block[k] for k in inputs), blank=case == "hybrid-static")
    actions, rewards = block["actions"], block["returns"]
    if actions.shape != (len(signed), SEARCH, signed.shape[1]) or rewards.shape != actions.shape[:2]:
        raise ValueError("Expected 65 measured commands for every training record")
    if not (np.abs(actions) <= 1).all() or not np.isfinite(rewards).all():
        raise ValueError("Invalid training outcomes")
    if not np.array_equal(actions[:, :PROBES], block["probes"]):
        raise ValueError("Teacher and probe commands differ")
    if case in ("hybrid-utility", "hybrid-static"):
        forecasts = block["wide_forecasts"]
        if forecasts.shape != (*rewards.shape, 4) or not np.isfinite(forecasts).all():
            raise ValueError("Invalid teacher forecasts")
        if not np.allclose(forecasts[:, :PROBES], block["forecasts"], atol=1e-9, rtol=0):
            raise ValueError("Inconsistent teacher and probe forecasts")
        return signed, shared, actions, rewards, _proxy(forecasts, block["probe_scores"])
    return signed, shared, actions[np.arange(len(actions)), rewards.argmax(1)]


def _loss(torch, case, samples, target, returns=None, scores=None):
    if case == "hybrid-cover":
        return ((samples - target[:, None]) ** 2).mean(-1).amin(1).mean()
    if case == "hybrid-energy":

        def distance(delta):
            return torch.linalg.vector_norm(delta, dim=-1).mean() / delta.shape[-1] ** 0.5

        return distance(samples - target[:, None]) - 0.5 * distance(samples[:, 0::2] - samples[:, 1::2])
    if case not in ("hybrid-utility", "hybrid-static"):
        raise ValueError("Unknown training objective")
    # Smooth the 65-action cloud to obtain gradients for new continuous commands.
    # Preserve the measured and predicted values at the original nine probes.
    d2 = ((samples[:, :, None] - target[:, None]) ** 2).mean(-1)
    bandwidth = (3 / SEARCH) ** (2 / samples.shape[2])
    attention = torch.softmax(-d2 / bandwidth, dim=-1)

    def augmented(x):
        return torch.cat((x[:, :PROBES], (attention * x[:, None]).sum(-1)), dim=1)

    choice = torch.softmax(4 * augmented(scores), dim=1)
    return -(choice * augmented(returns - returns.mean(1, keepdim=True))).sum(1).mean()


def fit(case, blocks, *, seed, device="cpu"):
    """Match the direct generator's minibatch schedule and noise stream across objectives."""
    if case not in CASES or not blocks:
        raise ValueError("Expected a registered hybrid objective and training records")
    return _fit(case, [_prepare(block, case) for block in blocks], seed, device)


def _fit(case, prepared, seed, device, *, width=WIDTH, schedule=None):
    """Keep inputs and training-only targets separate for the pilot ablations."""
    import torch

    from .direct import batches

    combined = np.concatenate([shared for _, shared, *_ in prepared])
    mean, scale = combined.mean(0), combined.std(0).clip(min=0.01)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    data = [
        [tensor(local), tensor((shared - mean) / scale), *(tensor(x) for x in targets)]
        for local, shared, *targets in prepared
    ]
    initial = _init(seed, data[0][0].shape[-1], len(mean), width=width)
    weights = {k: tensor(v).requires_grad_() for k, v in initial.items()}
    optimizer = torch.optim.Adam(weights.values(), lr=RATE)
    if schedule is None:
        schedule = batches(seed, [len(b[0]) for b in data], [b[0].shape[1] for b in data])
    for i, rows, noise in schedule:
        indices = torch.as_tensor(rows, device=device)
        signed, context, *target = (x.index_select(0, indices) for x in data[i])
        generated = _generate(weights, signed, context, tensor(noise), torch)
        loss = _loss(torch, case, generated, *target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    fitted = {k: v.detach().cpu().numpy().astype(float) for k, v in weights.items()}
    if not all(np.isfinite(v).all() for v in fitted.values()):
        raise ValueError("Nonfinite learned update")
    return {**fitted, "mean": mean, "scale": scale}
