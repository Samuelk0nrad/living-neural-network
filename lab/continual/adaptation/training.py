"""Train through the existing live regression, calibration and short/long history choice."""

import math

import torch

from ..attention import accelerated
from . import model
from .study import HISTORY, MOTION


def select(h, matrix, kind):
    """Use the same projections, products and softmax for each weighting control."""
    n = h.shape[-2]
    if n == 1 and kind != "self":
        return h
    a, b = matrix.chunk(2, dim=-1)
    z = h @ a
    q, k = z.chunk(2, dim=-1)
    scale = 1 / math.sqrt(q.shape[-1]) if kind == "select" else 0.0
    logits = (q @ k.transpose(-2, -1)) * scale
    diagonal = torch.eye(n, dtype=torch.bool, device=logits.device)
    mask = torch.logical_not(diagonal) if kind == "self" else diagonal
    attention = logits.masked_fill(mask, -torch.inf).softmax(-1)
    return h * (1 + ((attention @ z.tanh()) @ b.T).tanh())


def modulate(h, matrix, kind):
    if kind in model.WEIGHTING:
        return select(h, matrix, kind)
    if kind == "local":
        context = h
    elif kind == "cross":
        if h.shape[-2] == 1:
            return h
        context = (h.sum(dim=-2, keepdim=True) - h) / (h.shape[-2] - 1)
    else:
        raise ValueError("Unknown feature context")
    return h * (1 + (context @ matrix).tanh())


def features(x, past, weights, kind):
    """Gain is a function of the last eight real movements, also in held-out fits."""
    slope, bias, out, intercept, w, b, v = weights[-7:]
    sensors = x.shape[-1]
    movement = past[:, -MOTION:, -sensors:].transpose(1, 2)
    logits = (movement @ w + b).tanh() @ v
    gain = 1 + (logits - logits.mean(dim=-1, keepdim=True)).tanh()
    h = (x[..., None] * slope + bias).tanh() * gain[:, None, :, None]
    branch, _, gate = kind.rpartition("-")
    hidden = design = h
    if gate not in ("plain", "pool"):
        changed = modulate(h, weights[-8], gate)
        if branch != "prior":
            design = changed
        if branch != "fit":
            hidden = changed
    pooled = hidden.sum(dim=-2) / math.sqrt(sensors)
    if gate == "pool":
        pooled = pooled * (1 + (h.mean(dim=-2) @ weights[-8]).tanh())
    prior = (pooled @ out + intercept).tanh()
    return prior, design.flatten(-2) / math.sqrt(sensors * slope.numel())


def fit(x, prior, rewards, valid, eye, recipe):
    """Ridge correction to the prior. Last coordinate is a separately regularized intercept."""
    design = torch.cat((x * valid[..., None], valid[..., None]), dim=-1)
    gram = design @ design.transpose(-1, -2) + recipe.ridge * eye
    error = ((rewards - prior) * valid).unsqueeze(-1)
    dual, _ = torch.linalg.solve_ex(gram, error)
    coefficients = (design.transpose(-1, -2) @ dual).squeeze(-1)
    if not recipe.slope:
        return coefficients
    count = valid.sum(dim=-1, keepdim=True).clamp_min(1)

    def center(values):
        return (values - (values * valid).sum(dim=-1, keepdim=True) / count) * valid

    a, b = center(prior), center(rewards)
    slope = (a * b).sum(dim=-1, keepdim=True) / (a.square().sum(dim=-1, keepdim=True) + 0.001)
    fraction = (1 - slope).clamp(0, 1)
    if recipe.gradient in ("stop-slope", "stop-both"):
        fraction = fraction.detach()
    weight, bias = coefficients[..., :-1], coefficients[..., -1:]
    # At zero or one sample, the centered prior is zero and fraction is one.
    mean_x = design[..., :-1].sum(dim=-2) / count
    offset = (1 - fraction) * (weight * mean_x).sum(dim=-1, keepdim=True)
    return torch.cat((fraction * weight, bias + offset), dim=-1)


def apply_fit(x, prior, coefficients):
    correction = (x @ coefficients[..., :-1, None]).squeeze(-1)
    return prior + correction + coefficients[..., -1:]


def mix(short, long, target, eligible):
    difference = long - short
    size = difference.square().sum(dim=-1, keepdim=True)
    # Choose the denominator before dividing, so the exact tie also has a finite backward pass.
    use = (size > 0) & eligible
    fraction = ((target - short) * difference).sum(dim=-1, keepdim=True) / torch.where(use, size, 1.0)
    return torch.where(use, fraction.clamp(0, 1), 0.0)


def calibrate(x, prior, memory, eyes, recipe):
    rewards, valid = memory[..., -2], memory[..., -1]
    if not recipe.window:
        return fit(x, prior, rewards, valid, eyes[0], recipe), None

    def both(width, eye):
        # Column 0 predicts the last two real outcomes. Column 1 includes them for the next action.
        def windows(value):
            return torch.stack((value[:, -width - 2 : -2], value[:, -width:]), dim=1)

        return fit(windows(x), windows(prior), windows(rewards), windows(valid), eye, recipe)

    short, long = both(8, eyes[0]), both(16, eyes[1])
    a, b = (apply_fit(x[:, -2:], prior[:, -2:], c[:, 0]) for c in (short, long))
    eligible = valid[:, :-10].sum(dim=1, keepdim=True) > 0
    weight = mix(a, b, rewards[:, -2:], eligible)
    if recipe.gradient == "stop-both":
        weight = weight.detach()
    # Match the exact endpoint choice for weights zero and one.
    final = short[:, 1] + weight * (long[:, 1] - short[:, 1])
    return torch.where(weight == 1, long[:, 1], final), weight


def scores(memory, past, readings, weights, recipe, eyes):
    length = HISTORY if recipe.window else MOTION
    if memory.shape[1] != length or past.shape[1] != MOTION:
        raise ValueError("Wrong length for reward or movement context")
    observations = torch.cat((memory[..., :-2], readings), dim=1)
    prior, x = features(observations, past, weights, recipe.features)
    adjustment, weight = calibrate(x[:, :length], prior[:, :length], memory, eyes, recipe)
    return apply_fit(x[:, length:], prior[:, length:], adjustment), weight


def objective(weights, batch, mode, recipe, eyes, *, details=False):
    packed, actions, target = batch
    short = packed[:, -MOTION - 1 :]
    if not recipe.window and not recipe.slope and recipe.features == "plain":
        return accelerated.objective(
            weights, (short, actions, target), mode, eyes[0], penalty=recipe.ridge, details=details
        )
    _, past, readings, forecasts, movement = accelerated.forecast_pair(weights, short, actions, target, mode)
    memory = packed[:, :-1, past.shape[-1] :]
    predicted, _ = scores(memory, past, readings, weights, recipe, eyes)
    if recipe.gradient == "anchored":
        standard = accelerated.scores(memory, past, readings, weights, eyes[0], model.CASES["original"].ridge)
        # One forecast, two reward losses. Averaging the predictions would train a different objective.
        loss = 0.5 * (
            accelerated.pair_loss(standard, target, movement, 60.0, forecasts, False)
            + accelerated.pair_loss(predicted, target, movement, 60.0, forecasts, False)
        )
        return (loss, forecasts, predicted) if details else loss
    return accelerated.pair_loss(predicted, target, movement, 60.0, forecasts, details)


class Trainer(accelerated.Trainer):
    """Keep the original optimizer, per-layout CUDA graphs and independent motion context."""

    def __init__(self, net, recipe, *, device="cuda", dtype=torch.float32):
        if recipe not in model.RECIPES.values():
            raise ValueError("Unregistered training rule")
        self.recipe = recipe
        super().__init__(net, device, dtype)
        self.packed_history = HISTORY if recipe.window else MOTION
        self.eyes = (self.eye, torch.eye(16, device=self.device, dtype=dtype))

    def check_layout(self, net):
        if self.recipe.features == "plain":
            super().check_layout(net)
        elif (
            not isinstance(net, model.Interaction)
            or self.recipe.features != net.kind
            or len(net.weights) != len(net.dynamics.weights) + 8
            or net.weights[-8] is not net.matrix
            or net.matrix.shape != (model.FEATURES, model.FEATURES)
        ):
            raise ValueError("Wrong shared interaction weights")
        if net.history != MOTION:
            raise ValueError("Motion needs exactly eight steps")

    def reset(self, model):
        # Local and Cross have the same tensor shapes but apply different functions.
        self.check_layout(model)
        super().reset(model)

    def batch_loss(self, layout):
        index = self.indices.index_select(0, self.cursor).squeeze(0)
        batch = tuple(x.index_select(0, index) for x in self.data[layout])
        return objective(self.weights(), batch, self.mode, self.recipe, self.eyes)
