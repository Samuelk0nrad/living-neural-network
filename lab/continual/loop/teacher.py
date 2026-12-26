"""Optional training labels from held commands in a differentiable practice world."""

import math

import torch

from lab.continual.loop import pulse

SCALES = (0.003, 0.012, 0.04, 0.12, 0.28, 0.52, 0.98)


def _hold(source, world, command, t, horizon):
    total = 0.0
    for k in range(t, t + horizon):
        world, reward = source.step(world, command, k)
        total = total + reward
    return (total / horizon).reshape(len(command))


@torch.no_grad()
def target(source, world, t, *, horizon=16, iterations=1, scales=SCALES, initial=None):
    """Return a detached [lives, motors] label for the current pre-action state.

    Pass the same (possibly packed) source that stepped this world. Its steps
    must be functional, independent across lives and available through
    t + horizon - 1. Only the native reward enters the search. Start at zero
    or a clipped initial command. Each iteration keeps the incumbent on ties.

    For graph capture use static Python settings and numeric scales, or pass
    a 1-D scale tensor already on the command device. No policy is invoked.
    """
    if type(t) is not int or t < 0 or any(type(n) is not int or n < 1 for n in (horizon, iterations)):
        raise ValueError("Expected a nonnegative tick and positive integer horizon and iterations")
    template = source.u
    if template.ndim != 2 or any(x.shape[0] != len(template) or x.device != template.device for x in world):
        raise ValueError("World and source must have matching lives and device")
    if initial is not None and (
        initial.shape != template.shape or initial.device != template.device or initial.dtype != template.dtype
    ):
        raise ValueError("Initial command must match source.u")
    if isinstance(scales, torch.Tensor):
        if scales.ndim != 1 or scales.device != template.device or scales.dtype != template.dtype:
            raise ValueError("Use a scale vector on the command device with the command dtype")
    elif not isinstance(scales, (tuple, list)) or any(
        type(s) not in (float, int) or not math.isfinite(s) or s < 0 for s in scales
    ):
        raise ValueError("Use finite nonnegative step sizes")
    count = len(scales)
    if not count:
        raise ValueError("Provide at least one step size")

    state = tuple(x.detach().clone() for x in world)
    u = torch.zeros_like(template) if initial is None else initial.detach().clamp(-1, 1)
    # Outer axis is step size. Within it preserve every fit, life and queued command.
    branches = pulse.replicate(source, count)
    starts = tuple(pulse.copies(x, count) for x in state)
    for _ in range(iterations):
        with torch.enable_grad():
            command = u.detach().requires_grad_()
            base = _hold(source, state, command, t, horizon)
            # A fully queued horizon can be independent of the proposed command.
            (gradient,) = torch.autograd.grad(base.sum() + 0.0 * command.sum(), command)
        direction = gradient / gradient.square().mean(1, keepdim=True).sqrt().clamp_min(1e-10)
        if isinstance(scales, torch.Tensor):
            offsets = scales[:, None, None] * direction
        else:
            # Scalar kernel arguments avoid constructing a host tensor during capture.
            offsets = torch.stack([s * direction for s in scales])
        trials = (u + offsets).clamp(-1, 1)
        scores = _hold(branches, starts, trials.flatten(0, 1), t, horizon).reshape(count, -1)
        values = torch.cat((base.detach()[None], scores))
        actions = torch.cat((u[None], trials))
        valid = torch.isfinite(values) & torch.isfinite(actions).all(-1)
        best = torch.where(valid, values, -torch.inf).argmax(0, keepdim=True)
        u = actions.gather(0, best[..., None].expand(1, -1, u.shape[1])).squeeze(0)
    return u
