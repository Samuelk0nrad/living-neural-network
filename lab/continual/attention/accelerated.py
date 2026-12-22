"""Accelerate the existing two-step objective, including the differentiable reward fit.

PyTorch is an optional dependency used only during training and parity checks.
A frozen model still consists entirely of numeric NumPy weights. All layout
sizes and masks are inferred from the same packed simulations as in motion.py.
"""

import math

import numpy as np
import torch

from ...transfer.model import SCALE
from .retrieval import HEADS, LAGS, LOCAL


def parameters(net, device, dtype):
    return [torch.tensor(w, dtype=dtype, device=device, requires_grad=True) for w in net.weights]


def copy_back(net, weights):
    for w, t in zip(net.weights, weights, strict=True):
        a = t.detach().cpu().numpy()
        if w.shape != a.shape or not np.isfinite(a).all():
            raise ValueError("Invalid learned parameters")
        w[:] = a


def tensors(batch, device, dtype):
    return tuple(torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=dtype) for x in batch)


def retrieve(past, action, valid, w, mode):
    wq, wk, wv, wo = w
    b, t, channels = past.shape
    m = action.shape[-1]
    s = channels - m
    lags = torch.nn.functional.pad(past, (0, 0, LAGS - 1, 0)).unfold(1, LAGS, 1)
    keys = lags[:, :, :m].reshape(b, t, m * LAGS)
    values = lags[:, :, m:].reshape(b, t, s * LAGS)
    commands = torch.cat((past[:, 1 - LAGS :, :m].transpose(1, 2), action[..., None]), dim=-1)
    query = (commands @ wq).tanh().reshape(b, m, HEADS, -1).transpose(1, 2)
    filters = (query @ wk.transpose(-1, -2)).reshape(b, HEADS, -1) / math.sqrt(m * query.shape[-1])
    score = filters @ keys.transpose(1, 2)
    mask = valid[:, None, :]
    if mode == "signed":
        attention = score.tanh() * mask * mask.sum(-1, keepdim=True).clamp(min=1).rsqrt()
    elif mode == "attention":
        # A finite lower limit avoids a NaN backward on all-padding rows.
        attention = score.masked_fill(mask == 0, torch.finfo(score.dtype).min).softmax(-1) * mask
    else:
        raise ValueError("Unknown retrieval")
    pooled = (attention @ values).reshape(b, HEADS, s, LAGS)
    read = (pooled @ wv).tanh().transpose(1, 2).reshape(b, s, -1)
    return read @ wo


def predict(past, action, valid, weights, mode):
    ws, bs, context, wm, bm, wa, ba, out, bias = weights[:9]
    n = action.shape[-1]
    if mode != "original":
        past = past * valid[..., None]
    x = past[:, -LOCAL:].transpose(1, 2)
    local, gain = (x[:, n:] @ ws + bs).chunk(2, dim=-1)
    shared = local.tanh().mean(1) @ context
    motor = (x[:, :n] @ wm + bm).tanh()
    command = (action[..., None] * wa + ba).tanh()
    message = (motor * command).sum(1) / math.sqrt(n)
    hidden = local + shared[:, None] + gain * message[:, None]
    if mode != "original":
        hidden = hidden + retrieve(past, action, valid, weights[9:13], mode)
    return hidden.tanh() @ out + bias


def scores(history, past, readings, weights, eye, penalty, *, exponent=None):
    """Solve once per real prefix. No imagined action can change the fitted weights."""
    rewards = history[:, -LOCAL:, -2:-1]
    return score_streams(history, past, readings, weights, eye, penalty, rewards, exponent=exponent).squeeze(-1)


def score_streams(history, past, readings, weights, eye, penalty, rewards, *, exponent=None):
    """One ridge system per prefix, one right-hand side per reward stream."""
    slope, bias, out, intercept, w, b, v = weights[-7:]
    sensors = readings.shape[-1]
    movement = past[:, -LOCAL:, -sensors:].transpose(1, 2)
    logits = (movement @ w + b).tanh() @ v
    gain = 1 + (logits - logits.mean(dim=-1, keepdim=True)).tanh()
    history = history[:, -LOCAL:]
    valid = history[..., -1:]
    x = torch.cat((history[..., :-2], readings), dim=1)
    features = (x[..., None] * slope + bias).tanh() * gain[:, None, :, None]
    if exponent is None:
        prior = (features.sum(dim=-2) / math.sqrt(sensors) @ out + intercept).tanh()
    else:
        if not isinstance(exponent, torch.Tensor) or exponent.shape not in ((), (1,), slope.shape):
            raise ValueError("Expected a scalar or one exponent per reward feature")
        # Only the prior changes. Preserve the normalized inner products in the ridge fit.
        pooled = features.sum(dim=-2) * torch.exp(-math.log(sensors) * exponent)
        prior = (pooled @ out + intercept).tanh()
    features = features.flatten(-2) / math.sqrt(sensors * slope.numel())
    measured = features[:, :LOCAL] * valid
    design = torch.cat((measured, valid), dim=-1)
    kernel = design @ design.transpose(1, 2) + penalty * eye
    error = (rewards - prior[:, :LOCAL, None]) * valid
    # solve_ex avoids the device synchronization of solve. Each kernel is
    # positive definite by construction, including completely empty prefixes.
    alpha, _ = torch.linalg.solve_ex(kernel, error)
    correction = design.transpose(1, 2) @ alpha
    return prior[:, LOCAL:, None] + features[:, LOCAL:] @ correction[:, :-1] + correction[:, -1:]


def forecast_commands(weights, packed, actions, sensors, mode):
    """Predict two steps per proposal using only the preceding real measurements."""
    n, count, m = actions.shape
    split = m + sensors
    past = packed[:, :-1, :split]
    history = packed[:, :-1, split:]
    now = packed[:, -1, m:split]
    previous = past.repeat_interleave(count, dim=0)
    valid = history[..., -1].repeat_interleave(count, dim=0)
    command = actions.flatten(0, 1)
    first = predict(previous, command, valid, weights, mode)
    # Match the strict derivative mask in PairLoss, including exactly ±4.
    clipped = torch.where(first.abs() < 4, first, first.detach().clamp(-4, 4))
    frame = torch.cat((command, clipped), dim=-1)
    updated = torch.cat((previous[:, 1:], frame[:, None]), dim=1)
    mask = torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), dim=1)
    second = predict(updated, command, mask, weights, mode)
    forecasts = torch.stack((first, first + second), dim=1).reshape(n, 2 * count, sensors)
    return history, past, now[:, None] + SCALE * forecasts, forecasts


def forecast_pair(weights, packed, actions, target, mode):
    """Hold each of two commands twice. Both reward labels use the same predicted readings."""
    n, sensors = len(target), target.shape[-1] - 1
    history, past, readings, forecasts = forecast_commands(weights, packed, actions, sensors, mode)
    measured = target[..., :-1].cumsum(dim=2).reshape(n, 4, sensors)
    residual = forecasts - measured / SCALE
    motion_loss = ((1 + residual.square()).sqrt() - 1).mean()
    return history, past, readings, forecasts, motion_loss


def objective(weights, batch, mode, eye, *, penalty=0.01, strength=60.0, details=False, exponent=None, readout=None):
    packed, actions, target = batch
    history, past, readings, forecasts, motion_loss = forecast_pair(weights, packed, actions, target, mode)
    if readout is not None:
        readings = readout(batch, readings)
    predicted = scores(history, past, readings, weights, eye, penalty, exponent=exponent)
    return pair_loss(predicted, target, motion_loss, strength, forecasts, details)


def pair_loss(predicted, target, motion_loss, strength, forecasts, details):
    """Same absolute reward error and command gap for each training-time readout."""
    error = predicted - target[..., -1].reshape(len(target), 4)
    gap = (error[:, :2] - error[:, 2:]).sum(-1) * 0.25
    loss = motion_loss + 0.5 * (error.square().mean() + strength * gap.square().mean())
    return (loss, forecasts, predicted) if details else loss


def rates(steps, rate):
    """Match the project's Adam implementation, including epsilon placement."""
    index = np.arange(1, steps + 1)
    return rate * np.sqrt(1 - 0.999**index) / (1 - 0.9**index)


class Trainer:
    """One CUDA graph per layout. Capture and warm-up leave the optimizer pristine."""

    def __init__(self, model, device="cuda", dtype=torch.float32, *, pooling="sqrt", step_power=None, twins=None):
        self.model = model
        self.history = model.history
        self.packed_history = self.history
        self.penalty = model.penalty
        self.mode = getattr(model.dynamics, "mode", "original")
        self.pooling = pooling
        if pooling not in ("sqrt", "mean", "scalar", "features"):
            raise ValueError("Unknown reward pooling rule")
        if twins not in (None, "labels", "contrast"):
            raise ValueError("Unknown paired reward objective")
        if sum((pooling != "sqrt", step_power is not None, twins is not None)) > 1:
            raise ValueError("Change only one trained component per comparison")
        self.twins = twins
        self.check_layout(model)
        self.device = torch.device(device)
        self.dtype = dtype
        # Keep the fixed multiplier's input alive across graph replays.
        self.fixed_exponent = torch.ones((), device=device, dtype=dtype) if pooling == "mean" else None
        self.eye = torch.eye(LOCAL, device=device, dtype=dtype)
        self.shapes = [a.shape for a in model.weights]
        self.sizes = [a.size for a in model.weights]
        self.step_factors = None
        if step_power is not None:
            from .width import multipliers

            factors = np.repeat(multipliers(model, step_power), self.sizes)
            self.step_factors = torch.as_tensor(factors, device=device, dtype=dtype)
        self.vector = torch.tensor(
            np.concatenate([w.ravel() for w in model.weights]), device=device, dtype=dtype, requires_grad=True
        )
        self.mean = torch.zeros_like(self.vector)
        self.square = torch.zeros_like(self.vector)
        self.cursor = torch.zeros(1, device=device, dtype=torch.long)
        self.graphs = {}

    def check_layout(self, model):
        learned = self.pooling in ("scalar", "features")
        size = 1 if self.pooling == "scalar" else model.weights[-7].size
        if len(model.weights) != len(model.dynamics.weights) + 7 + int(learned) or (
            learned and model.weights[-8].shape != (size,)
        ):
            raise ValueError("Unexpected reward exponent layout")

    def weights(self):
        return [w.view(shape) for w, shape in zip(self.vector.split(self.sizes), self.shapes, strict=True)]

    def batch_loss(self, layout):
        index = self.indices.index_select(0, self.cursor).squeeze(0)
        batch = tuple(x.index_select(0, index) for x in self.data[layout])
        weights = self.weights()
        exponent = weights[-8] if self.pooling in ("scalar", "features") else self.fixed_exponent
        if self.twins is None:
            return objective(weights, batch, self.mode, self.eye, penalty=self.penalty, exponent=exponent)
        from . import twin_loss

        return twin_loss.objective(weights, batch, self.mode, self.eye, penalty=self.penalty, variant=self.twins)

    def step(self, layout):
        loss = self.batch_loss(layout)
        (g,) = torch.autograd.grad(loss, self.vector)
        with torch.no_grad():
            self.trace.index_copy_(0, self.cursor, loss.reshape(1))
            self.mean.mul_(0.9).add_(g, alpha=0.1)
            self.square.mul_(0.999).addcmul_(g, g, value=0.001)
            update = self.rates.index_select(0, self.cursor) * self.mean / (self.square.sqrt() + 1e-8)
            if self.step_factors is not None:
                update.mul_(self.step_factors)
            self.vector.sub_(update)
            self.cursor.add_(1)

    def prepare(self, data, schedule, *, rate=0.002, capture=True):
        if not data or not schedule or not 0 < rate < np.inf:
            raise ValueError("Expected complete training batches and positive rate")
        fields = 3 if self.twins is None else 4
        if any(len(b) != fields or b[0].ndim != 3 or b[0].shape[1] != self.packed_history + 1 for b in data):
            raise ValueError("Training data does not match model history")
        lengths = {len(b[0]) for b in data}
        if len(lengths) != 1 or any(any(len(v) != len(b[0]) for v in b) for b in data):
            raise ValueError("Expected matching layouts")
        if self.twins is not None and any(b[3].shape != (len(b[0]), LOCAL + 4) for b in data):
            raise ValueError("Expected twelve alternative reward labels per fork")
        order, indices = zip(*schedule, strict=True)
        rows = np.stack(indices)
        if (
            set(order) != set(range(len(data)))
            or rows.ndim != 2
            or not rows.size
            or rows.dtype.kind not in "iu"
            or rows.min() < 0
            or rows.max() >= lengths.pop()
        ):
            raise ValueError("Invalid training schedule")
        self.order = order
        self.indices = torch.as_tensor(rows, device=self.device, dtype=torch.long)
        self.data = [tensors(batch, self.device, self.dtype) for batch in data]
        self.rates = torch.as_tensor(rates(len(order), rate), device=self.device, dtype=self.dtype)
        self.trace = torch.zeros_like(self.rates)
        self.graphs.clear()
        if capture:
            self._capture()
        self.reset(self.model)

    def reset(self, model):
        """Restore fresh parameters and optimizer state on the same data and schedule."""
        if (
            [a.shape for a in model.weights] != self.shapes
            or getattr(model.dynamics, "mode", "original") != self.mode
            or model.penalty != self.penalty
            or model.history != self.history
        ):
            raise ValueError("Cannot change architecture during replay")
        self.model = model
        with torch.no_grad():
            self.vector.copy_(
                torch.as_tensor(
                    np.concatenate([a.ravel() for a in model.weights]), device=self.device, dtype=self.dtype
                )
            )
            for buffer in (self.mean, self.square, self.cursor, self.trace):
                buffer.zero_()

    def _capture(self):
        if self.device.type != "cuda":
            raise ValueError("Graph replay needs a CUDA device")
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for layout in range(len(self.data)):
                for _ in range(3):
                    self.cursor.zero_()
                    self.step(layout)
                self.cursor.zero_()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.step(layout)
                self.graphs[layout] = graph
        torch.cuda.current_stream(self.device).wait_stream(stream)

    def train(self):
        if self.cursor.item() != 0:
            raise ValueError("Reset before a second fit")
        if self.graphs:
            for layout in self.order:
                self.graphs[layout].replay()
        else:
            for layout in self.order:
                self.step(layout)
        trace = self.trace.cpu().numpy().copy()
        if self.cursor.item() != len(self.order) or not np.isfinite(trace).all():
            raise ValueError("Invalid training trace")
        copy_back(self.model, self.weights())
        return trace
