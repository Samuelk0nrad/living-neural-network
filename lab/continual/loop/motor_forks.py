"""Four held commands from one history. Training-only anonymous sensor contrasts."""

import torch


def draw_pairs(action, generator=None, *, twins=False):
    """Choose two distinct wires per life, optionally for an entire [step, life, wire] tape."""
    if action.ndim not in (2, 3) or action.shape[-1] < 2:
        raise ValueError("A motor fork needs at least two wires")
    batch, motors = action.shape[-2:]
    if twins and batch % 2:
        raise ValueError("Twins require two equal halves")
    size = (*action.shape[:-2], batch // 2 if twins else batch)
    # Draw the second index in the list with the first omitted. No rejection loop.
    a = torch.randint(motors, size, device=action.device, generator=generator)
    b = torch.randint(motors - 1, size, device=action.device, generator=generator)
    pair = torch.stack((a, b + (b >= a)), -1)
    return torch.cat((pair, pair), -2) if twins else pair


def commands(action, generator=None, *, twins=False, groups=1, pair=None):
    """Return ++,+-,-+,-- in fit-major order. Pass an unpacked, already twinned action.

    A prepared [life, 2] pair from draw_pairs consumes no draws. Otherwise a
    separate generator keeps these interventions off the history's RNG stream.
    """
    if action.ndim != 2 or action.shape[1] < 2 or type(groups) is not int or groups < 1:
        raise ValueError("Expected ungrouped actions with at least two motors and a positive fit count")
    if twins and len(action) % 2:
        raise ValueError("Twins require two equal halves")
    if pair is None:
        pair = draw_pairs(action, generator, twins=twins)
    elif pair.shape != (len(action), 2) or pair.dtype != torch.long or pair.device != action.device:
        raise ValueError("Use two prepared wire indices per life on the action device")
    elif twins:
        pair = pair[: len(action) // 2].repeat(2, 1)
    wire = torch.arange(action.shape[1], device=action.device)
    a, b = wire == pair[:, :1], wire == pair[:, 1:]
    flip = -action
    corners = action, torch.where(b, flip, action), torch.where(a, flip, action), torch.where(a | b, flip, action)
    return tuple(u.repeat(groups, 1) for u in corners) if groups > 1 else corners


def contrasts(corners):
    """Return mean, effect A, effect B and mixed effect for (++,+-,-+,--)."""
    a, b, c, d = corners
    plus, minus = a + b, c + d
    left, right = a - b, c - d
    return (plus + minus) * 0.25, (plus - minus) * 0.25, (left + right) * 0.25, (left - right) * 0.25


def terms(pred, targets, x, *, mixed, null, relative=0.0, main=1.0, direct=1.0, effect=0.0, pulse_relative=1.0):
    """Return total, mean, summed main and mixed squared errors per fit.

    pred contains four forecast rows and targets four raw observations, each
    [fits * lives, sensors]. null is a boolean vector selecting the balanced
    sign control. Other weights may be scalars or vectors of the same length.
    mixed=0 removes interaction training. relative interpolates toward the
    bounded main-to-mixed energy ratio. effect adds pulse's diagonal loss.
    """
    if null.ndim != 1 or null.dtype != torch.bool or not len(null):
        raise ValueError("Expected a boolean null flag per fit")
    groups = len(null)
    if x.ndim != 2 or x.shape[0] % groups or len(pred) != 4 or len(targets) != 4:
        raise ValueError("Expected four sensor packets per fit with equal life counts")
    if any(v.shape != x.shape for v in (*pred, *targets)):
        raise ValueError("All corner packets must match the current observation")
    for weight in (mixed, relative, main, direct, effect, pulse_relative):
        if torch.is_tensor(weight) and weight.shape != null.shape:
            raise ValueError("Expected a scalar or one weight per fit")

    def energy(v):
        return v.square().reshape(groups, -1).mean(1)

    m, a, b, p = contrasts(pred)
    with torch.no_grad():
        y, u, v, i = contrasts(5 * (obs - x) for obs in targets)
        ratio = (0.0025 + 0.5 * (energy(u) + energy(v))) / (0.0025 + energy(i))
        weight = mixed * (1 + relative * (ratio.clamp(1, 16) - 1))

    drift = energy(m - y)
    motion = energy(a - u) + energy(b - v)
    # Same two signs, labels and curvature in both lanes. Only the cross term differs.
    label = i.unflatten(0, (groups, -1))
    second = torch.where(null[:, None, None], -label, label).flatten(0, 1)
    interaction = 0.5 * (energy(p - i) + energy(p - second))
    total = direct * drift + main * motion + weight * interaction
    if torch.is_tensor(effect) or effect:
        # Opposite corners cancel p and i. Keep pulse's full-difference scale.
        from .pulse import signed_error

        exchange = torch.zeros_like(null)
        if not torch.is_tensor(pulse_relative):
            pulse_relative = torch.full_like(drift, pulse_relative)

        def diagonal(j, k):
            left, right = targets[j].detach(), targets[k].detach()
            return signed_error(pred[j], pred[k], left, right, exchange, pulse_relative, groups)

        total = total + 0.5 * effect * (diagonal(0, 3) + diagonal(1, 2))
    return total, drift, motion, interaction
