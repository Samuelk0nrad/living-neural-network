"""Train two reward assignments on the same pair of two-step motion forecasts."""

import torch

from . import accelerated
from .retrieval import LOCAL


def objective(weights, batch, mode, eye, *, penalty=0.01, strength=60.0, variant="labels"):
    """Average two ordinary losses, or put extra weight on the change in action advantage.

    The fourth array holds eight alternative history rewards followed by the
    two rewards for each branch. Only the history participates in the solve.
    """
    if variant not in ("labels", "contrast"):
        raise ValueError("Expected labels or contrast")
    packed, actions, target, alternative = batch
    n = packed.shape[0]
    if (
        packed.ndim != 3
        or packed.shape[1] < LOCAL + 1
        or actions.ndim != 3
        or actions.shape[:2] != (n, 2)
        or target.ndim != 4
        or target.shape[:3] != (n, 2, 2)
        or alternative.shape != (n, LOCAL + 4)
    ):
        raise ValueError("Expected paired two-step commands and twelve alternative rewards per fork")
    history, past, readings, _, motion_loss = accelerated.forecast_pair(weights, packed, actions, target, mode)
    original = torch.cat((history[:, -LOCAL:, -2], target[..., -1].reshape(n, 4)), dim=1)
    labels = torch.stack((original, alternative), dim=-1)
    predicted = accelerated.score_streams(history, past, readings, weights, eye, penalty, labels[:, :LOCAL])
    error = predicted - labels[:, LOCAL:]
    gap = (error[:, :2] - error[:, 2:]).sum(dim=1) * 0.25
    pair = gap.square().mean(dim=-1)
    if variant == "contrast":
        # No host-side decisions or dynamic indexing inside a captured CUDA graph.
        changed = (original != alternative).any(dim=1)
        difference = gap[:, 0] - gap[:, 1]
        pair = torch.where(changed, 0.5 * pair + 0.25 * difference.square(), pair)
    return motion_loss + 0.5 * (error.square().mean() + strength * pair.mean())
