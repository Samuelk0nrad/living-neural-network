"""Use a measured preference between commands alongside the original two-step losses."""

from copy import copy

import numpy as np

from ..transfer.model import SCALE
from .rank_training import BRANCH_SIGNS, RankLoss

TEMPERATURE = 0.03


def dataset(base, mask, gap):
    """Keep inputs unchanged. Append one signed gap to each fork's four targets.

    The caller averages the two measured command-minus-zero gaps before
    packing. Unmeasured rows and measured ties contribute zero preference.
    """
    packed, actions, labels = base
    n = len(packed)
    mask, gap = np.asarray(mask), np.asarray(gap, dtype=float)
    if (
        actions.ndim != 3
        or actions.shape[:2] != (n, 2)
        or labels.ndim != 4
        or labels.shape[:3] != (n, 2, 2)
        or mask.dtype != np.bool_
        or mask.shape != (n,)
        or gap.shape != (n,)
    ):
        raise ValueError("Expected one boolean selection and signed gap per two-branch fork")
    signed = np.where(mask, gap, 0.0)
    if not np.isfinite(signed).all():
        raise ValueError("Selected gaps must be finite")
    column = np.broadcast_to(signed[:, None, None, None], (n, 2, 2, 1))
    return packed, actions, np.concatenate((labels, column), axis=-1)


def preference(predicted, gap, strength):
    """Per-fork logistic loss and derivative with respect to the full predicted gap."""
    z = -np.sign(gap) * predicted / TEMPERATURE
    loss = (strength / 2) * TEMPERATURE * np.abs(gap) * np.logaddexp(0.0, z)
    derivative = -(strength / 2) * gap * np.exp(-np.logaddexp(0.0, -z))
    return loss, derivative


class PreferenceLoss(RankLoss):
    """Preserve both endpoint losses and the short contrast on every example."""

    def __init__(self, net, strength=60.0):
        super().__init__(net, strength)

    def loss_and_gradients(self, packed, actions, target):
        if target.ndim != 4 or target.shape[1:3] != (2, 2) or target.shape[-1] < 3:
            raise ValueError("Expected two steps per branch and an extra gap column")
        gaps = target[..., -1]
        if not np.isfinite(gaps).all() or not (gaps == gaps[:, :1, :1]).all():
            raise ValueError("The four endpoints must share one finite signed gap")
        # A shallow view shares model parameters but keeps labels local to this batch.
        batch = copy(self)
        batch.gap = gaps[:, 0, 0]
        return RankLoss.loss_and_gradients(batch, packed, actions, np.ascontiguousarray(target[..., :-1]))

    def _endpoint_loss(self, past, now, memory, prediction, delta, reward):
        if not self.strength or not self.gap.any():
            return super()._endpoint_loss(past, now, memory, prediction, delta, reward)

        values = self._values(past, now + SCALE * prediction, memory)
        d = (values - reward.reshape(-1, 4)) @ BRANCH_SIGNS / 4
        extra, derivative = preference(values @ BRANCH_SIGNS / 2, self.gap, self.strength)

        # Each endpoint contributes ±1/2 to its pair's full gap. The endpoint
        # gradients average over 4N rows, so a loss averaged over N pairs
        # contributes ±2 times its derivative to each endpoint residual.
        shift = self.strength * d + 2 * derivative
        adjusted = reward - (shift[:, None] * BRANCH_SIGNS).ravel()
        loss, grad, readout = self.model._endpoint_loss(past, now, memory, prediction, delta, adjusted)
        # The shifted residual already gives the desired gradient. Restore
        # the original scalar loss and add both pair losses once, over all N.
        correction = shift * d + 0.5 * shift**2
        return float(loss + np.mean(0.5 * self.strength * d**2 + extra - correction)), grad, readout
