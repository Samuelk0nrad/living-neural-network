"""Supervise the actual two-step alternatives using the original differentiable world model."""

import torch

from ...transfer.model import SCALE
from ..attention import accelerated
from . import data


def comparison(predicted, measured, method, weighting=None):
    """Both inputs are [prefix, action] means over the two predicted or measured rewards."""
    if predicted.ndim != 2 or measured.shape != predicted.shape or predicted.shape[1] < 2:
        raise ValueError("Expected matched action scores within each prefix")
    if weighting is not None and method != "pairs":
        raise ValueError("Spread weighting requires the All pairs objective")
    width = predicted.shape[1]
    error = predicted - measured
    if method == "zero":
        return (error[:, 1:] - error[:, :1]).square().mean() / 4
    if method in ("pairs", "effects"):
        # Sum of squared pair differences = width times the sum of squared deviations.
        squared = (error - error.mean(dim=1, keepdim=True)).square()
        if weighting is not None:
            floor, scale = weighting
            spread = measured.std(dim=1, keepdim=True, correction=0)
            squared = squared * (scale / spread.clamp_min(floor))
        return squared.mean() * (width / (2 * (width - 1)))
    if method == "soft":
        t = data.TEMPERATURE
        p = (measured / t).log_softmax(dim=1)
        q = (predicted / t).log_softmax(dim=1)
        return (p.exp() * (p - q)).sum(dim=1).mean() * (width / (width - 1) * t**2)
    if method == "regret":
        # SPO+ for one choice, squared and rescaled. Average the comparator
        # over true maximizers, so a tie cannot make array order informative.
        best = measured == measured.amax(dim=1, keepdim=True)
        adjusted = 2 * predicted - measured
        reference = (best * adjusted).sum(dim=1) / best.sum(dim=1)
        return (adjusted.amax(dim=1) - reference).square().mean() / 16
    raise ValueError("Unknown menu loss")


def _motion(error):
    return ((1 + error.square()).sqrt() - 1).mean()


def measured_readings(batch, readings):
    """Absolute endpoints in action-major order. Never feed these back into the dynamics."""
    packed, actions, target = batch
    m, s = actions.shape[-1], readings.shape[-1]
    now = packed[:, -1, m : m + s]
    return (now[:, None] + target[..., :-1].cumsum(dim=2).reshape_as(readings)).detach()


def detached_readings(batch, readings):
    return readings.detach()


READOUTS = {"joint": None, "detached": detached_readings, "measured": measured_readings}


def menu_loss(weights, batch, mode, eye, penalty, method, readout=None, weighting=None):
    """Absolute motion and reward still train on every command, including zero."""
    packed, actions, target = batch
    sensors = target.shape[-1] - 1
    history, past, readings, forecasts = accelerated.forecast_commands(weights, packed, actions, sensors, mode)
    if readout is not None:
        readings = readout(batch, readings)
    predicted = accelerated.scores(history, past, readings, weights, eye, penalty).reshape_as(target[..., -1])
    residual = forecasts.reshape_as(target[..., :-1]) - target[..., :-1].cumsum(dim=2) / SCALE
    motion = _motion(residual)
    if method == "effects":
        motion = 0.5 * (motion + _motion(residual - residual.mean(dim=1, keepdim=True)))
    measured = target[..., -1]
    decision = comparison(predicted.mean(dim=2), measured.mean(dim=2), method, weighting)
    return motion + 0.5 * (predicted - measured).square().mean() + 30 * decision


def objective(weights, pairs, menus, mode, eye, penalty, method, readout=None, weighting=None):
    ordinary = accelerated.objective(weights, pairs, mode, eye, penalty=penalty, readout=readout)
    alternatives = menu_loss(weights, menus, mode, eye, penalty, method, readout, weighting)
    n = pairs[1].shape[0] * pairs[1].shape[1]
    m = menus[1].shape[0] * menus[1].shape[1]
    return (n * ordinary + m * alternatives) / (n + m)


class Trainer(accelerated.Trainer):
    """Shuffle the two groups independently, sharing a single optimizer and CUDA graph per layout."""

    def __init__(self, model, method, *, allocation="standard", reward_input="joint", weighting=None, **kwargs):
        if method not in data.METHODS:
            raise ValueError("Unknown decision loss")
        if reward_input not in READOUTS:
            raise ValueError("Unknown input to the reward objective")
        self.readout = READOUTS[reward_input]
        self.weighting = weighting
        super().__init__(model, **kwargs)
        self.method = method
        self.width = data.ALLOCATIONS[allocation][0]

    def prepare(self, examples, schedule, *, rate=0.002, capture=True):
        order, pairs, menus = schedule
        if (
            not examples
            or pairs.shape != (len(order), data.PAIR_BATCH)
            or menus.shape != (len(order), data.MENU_BATCH * data.WIDTH // self.width)
            or menus.dtype.kind not in "iu"
            or not menus.size
            or menus.min() < 0
        ):
            raise ValueError("Invalid pair and menu schedule")
        for group in examples:
            if len(group) != 6 or menus.max() >= len(group[3]):
                raise ValueError("Incomplete menu data")
            for (packed, actions, target), k in ((group[:3], 2), (group[3:], self.width)):
                if (
                    actions.ndim != 3
                    or target.ndim != 4
                    or actions.shape[:2] != (len(packed), k)
                    or target.shape[:3] != (len(packed), k, 2)
                    or packed.shape != (len(packed), self.history + 1, actions.shape[2] + 2 * target.shape[3])
                    or packed.shape[1:] != group[0].shape[1:]
                    or actions.shape[2] != group[1].shape[2]
                ):
                    raise ValueError("Expected aligned prefix, command and endpoint arrays")
        self.menus = [accelerated.tensors(group[3:], self.device, self.dtype) for group in examples]
        self.menu_indices = torch.as_tensor(menus, device=self.device, dtype=torch.long)
        super().prepare(
            [group[:3] for group in examples], list(zip(order, pairs, strict=True)), rate=rate, capture=capture
        )

    def batches(self, layout):
        def sample(groups, indices):
            index = indices.index_select(0, self.cursor).squeeze(0)
            return tuple(x.index_select(0, index) for x in groups[layout])

        return sample(self.data, self.indices), sample(self.menus, self.menu_indices)

    def batch_loss(self, layout):
        pairs, menus = self.batches(layout)
        return objective(
            self.weights(), pairs, menus, self.mode, self.eye, self.penalty, self.method, self.readout, self.weighting
        )
