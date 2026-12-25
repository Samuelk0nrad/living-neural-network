"""Supervise the effects of a single action with re-closed physical trajectories.

Training only. All branches start from one observed history, then receive
their own fresh readings. A copy of the acting update supplies local gradients.
"""

import torch

from .config import GAP_LOSSES
from .learning import prediction


def remember(net, h, x, r, u, noise, price, count):
    """Revisit the issued action, writing only memory before the next packet."""
    dx, blank = torch.zeros_like(x), torch.zeros_like(r)
    for j in range(2):
        state, _ = net(h, x, dx, r, blank, u, noise, blank, price)
        h = torch.where((count > j)[:, None, None], state, h)
    return h


def _branches(
    net, env, world, i, h, x, r, price, commands, offset=None, *, writes=None, inspect=False, events=4, serial=False
):
    """Use common motor noise and the same arrival clock as the real trajectory."""

    def follow(initial, error=None):
        previous, last, state, z, u = x, r, world, h, initial
        trace = []
        if inspect:
            issued, memory = [], []
        score = None
        for t in range(i, i + events):
            if score is not None:
                current = env.observe(state, t)
                if t == i + 1 and error is not None:
                    # Intervene on the packet the controller sees once. The
                    # underlying physical state and feedback remain real.
                    current = current + error
                feedback = env.feedback(score, t)
                z, y = net(
                    z,
                    current,
                    current - previous,
                    feedback,
                    feedback - last,
                    u,
                    env.noise[t - t % 2],
                    env.elapsed * 0.5,
                    price,
                )
                u = net.motor(y)
                previous, last = current, feedback
            state, score = env.step(state, u, t)
            if writes is not None and (t < i + events - 1 or inspect):
                z = remember(net, z, previous, last, u, env.noise[t - t % 2], price, writes[t])
            if inspect:
                issued.append(u)
                memory.append(z)
            if t == i:
                change = env.observe(state, t + 1) - x
            trace.append(score)
        if inspect:
            return torch.stack(trace), change, torch.stack(issued), torch.stack(memory)
        return torch.stack(trace), change

    if offset is None:
        if serial:
            # Keep each matrix multiply the same size as the uninterrupted
            # life. Small changes of rounding can compound in long branches.
            rows = [follow(command) for command in commands]
            return tuple(torch.stack(values) for values in zip(*rows, strict=True))
        return torch.vmap(follow)(commands)
    return torch.vmap(follow)(commands, offset)


@torch.no_grad()
def continuations(net, env, world, i, h, x, r, price, commands, *, writes=None, events=4, serial=False):
    return _branches(net, env, world, i, h, x, r, price, commands, writes=writes, events=events, serial=serial)


def importance(gradient, weighting):
    """Keep half of the uniform loss, even on readings currently ignored."""
    square = gradient.detach().square() + 1.0e-12
    weights = 0.5 + 0.5 * square / square.mean(-1, keepdim=True)
    if weighting == "own":
        return weights
    if weighting != "other" or weights.shape[1] < 2:
        raise ValueError("Exchanging sensitivity requires at least two lives")
    # Preserve the multiset of weights at each port for every branch.
    return weights.roll(1, dims=1)


def sensitive_continuations(net, env, world, i, h, x, r, price, commands):
    """Differentiate the subsequent physical return through one arriving packet.

    All lives and all branches are independent. Differentiating a sum
    therefore gives one gradient per branch, life and sensor. The derivative
    is training data only. No gradient goes back into preceding decisions.
    """
    with torch.enable_grad():
        delta = x.new_zeros((len(commands), *x.shape), requires_grad=True)
        trace, dx = _branches(
            net,
            env,
            tuple(v.detach() for v in world),
            i,
            h.detach(),
            x.detach(),
            r.detach(),
            price.detach(),
            commands.detach(),
            delta,
        )
        (gradient,) = torch.autograd.grad(trace[:, 1:].sum(), delta)
    return trace.detach(), dx.detach(), gradient


def targets(trace, r, horizon, centered, *, reference_only=False):
    """Use three independent reference actions to avoid shrinking an in-sample difference."""
    if trace.shape[:2] != (6, 4) or horizon not in (1, 4):
        raise ValueError("Expected six continuations of four events")
    scores = trace[:, :horizon].mean(1)
    reference = scores[3:].mean(0) if centered else r
    # Local perturbations do not represent a uniformly drawn action.
    competitors = scores[3:] if reference_only else scores[1:]
    win = 0.5 + 0.5 * (scores[:1] - competitors).sign().mean(0)
    return scores[:3] - reference, win


RADIUS = 0.1
# Measured on development weights before any correction training. See
# correction-design.md for the norm check against the motor objective.
CORRECTION_WEIGHT = 64


def challengers(commands, reach):
    """Keep the issued command and all three independent references unchanged."""
    if reach == "broad":
        return commands
    if reach not in ("near", "rescaled") or len(commands) != 6:
        raise ValueError("Expected a pair of alternatives and three references")
    delta = torch.where(commands[1] >= 0, RADIUS, -RADIUS).to(commands.dtype)
    issued = commands[0]
    return torch.cat(
        (torch.stack((issued, (issued + delta).clamp(-1, 1), (issued - delta).clamp(-1, 1))), commands[3:])
    )


def correction_loss(motor, queries, realized, estimate, reach, teacher):
    """Local positive-advantage regression, using measured or estimated differences.

    At the issued motor value this has the gradient of a weighted squared
    error to the two alternatives. Detach the entire correction, including
    the forecast, so this extra gradient only teaches the acting update.
    """
    if teacher == "base":
        return motor.new_zeros(())
    if teacher not in ("self", "real", "crossed"):
        raise ValueError("Unknown teaching source")
    with torch.no_grad():
        scores = realized if teacher == "real" else estimate
        benefit = (scores[1:] - scores[:1]).clamp_min(0)
        variance = 1 / 3 if reach == "broad" else RADIUS**2
        direction = (benefit * (queries[1:] - queries[:1])).sum(0) / variance
        if teacher == "crossed":
            if len(direction) < 2:
                raise ValueError("Exchanging direction requires at least two lives")
            direction = direction.roll(1, dims=0)
    return -CORRECTION_WEIGHT * (direction * (motor - motor.detach())).sum(-1).mean()


def action_continuations(net, env, world, i, h, x, r, price, commands):
    """Local derivative of four-event mean reward with respect to the first command.

    All later commands respond to the intervened history. The three
    independent references have no dependence on the three queries.
    """
    with torch.enable_grad():
        u = commands.detach().requires_grad_()
        trace, dx = _branches(
            net, env, tuple(v.detach() for v in world), i, h.detach(), x.detach(), r.detach(), price.detach(), u
        )
        (slopes,) = torch.autograd.grad(trace.mean(1).sum(), u)
    return trace.detach(), dx.detach(), slopes.detach()


def guidance_loss(motor, estimate, target, key):
    """A local teaching signal. Neither the slope nor the targets steer a real visit."""
    if key not in ("slope", "own_slope", "real_slope", "crossed_slope"):
        raise ValueError("Unknown action derivative experiment")
    # Estimate and target are in reward units, like an unscaled return.
    loss = 32 * (5 * (estimate - target.detach())).square().sum(-1).mean()
    if key == "slope":
        return loss
    direction = target[0] if key == "real_slope" else estimate[0]
    if key == "crossed_slope":
        if len(direction) < 2:
            raise ValueError("Exchanging direction requires at least two lives")
        direction = direction.roll(1, dims=0)
    # Send the indicated gradient through the actual motor readout only.
    # Its linearization has zero value at the issued action.
    return loss - 4 * (direction.detach() * (motor - motor.detach())).sum(-1).mean()


def pair_loss(prediction, truth, kind):
    """Unordered pairs among the three queries. Both arguments are scaled by five."""
    if prediction.shape != truth.shape or prediction.shape[0] != 3:
        raise ValueError("Compare the same three queries")
    if kind == "order":
        # A cyclic shift gives all three unordered pairs exactly once.
        score = prediction - prediction.roll(1, dims=0)
        gap = truth - truth.roll(1, dims=0)
        # Each pair has the same derivative at a tied prediction as in
        # the 64x squared-gap loss. A real tie has no ordering label.
        return 25.6 * (gap.abs() * torch.nn.functional.softplus(-gap.sign() * score / 0.1)).mean()
    return {"amplify": 64, "strong": 512}[kind] * (3 * (prediction - truth).var(dim=0, unbiased=False).mean())


def forecast(net, h, x, r, command, noise, price, mode):
    """Query the same state privately, allowing interaction between motors on the second call."""
    dx, blank = torch.zeros_like(x), torch.zeros_like(r)
    motor_pool = None
    if mode != "single":
        if mode not in ("prepare", "joint", "local"):
            raise ValueError("Invalid forecast schedule")
        first = torch.zeros_like(command) if mode == "prepare" else command
        previous = h
        h, _ = net(h, x, dx, r, blank, first, noise, blank, price)
        if mode == "local":
            # Matched ablation. Each column keeps its own proposed action
            # but receives only pre-query states from the other motors.
            motor_pool = previous.mean(2, keepdim=True) + (h - previous) / h.shape[2]
    return net(h, x, dx, r, blank, command, noise, blank, price, motor_pool=motor_pool)[1]


def supervise_effect(
    net,
    env,
    world,
    i,
    h,
    y,
    x,
    r,
    proposed,
    price,
    alternatives,
    horizon,
    centered,
    *,
    weighting=None,
    guidance=None,
    mode="single",
    correction=None,
    writes=None,
):
    """Estimate three interventions, including the actual command, with the same weights."""
    commands = torch.cat((proposed.detach()[None], alternatives.detach()))
    if correction:
        if guidance != "amplify":
            raise ValueError("Corrections require the amplified four-step comparison")
        commands = challengers(commands, correction[0])
    motion_weight = None
    slopes = None
    derivative = guidance is not None and guidance not in GAP_LOSSES
    if writes is not None and (derivative or weighting is not None):
        raise ValueError("A silent continuation requires the same state updates in every target")
    if guidance is not None and ((derivative and weighting is not None) or not centered or horizon != 4):
        raise ValueError("Guidance needs a four-event effect and one target derivative at most")
    if derivative:
        trace, dx, slopes = action_continuations(net, env, world, i, h, x, r, price, commands)
    elif weighting is None:
        trace, dx = continuations(net, env, world, i, h, x, r, price, commands, writes=writes)
    else:
        trace, dx, gradient = sensitive_continuations(net, env, world, i, h, x, r, price, commands)
        motion_weight = importance(gradient[:3], weighting).flatten(0, 1)
    change, win = targets(trace, r, horizon, centered, reference_only=bool(correction))

    def query(command):
        return forecast(net, h, x, r, command, env.noise[i], price, mode)

    queries = commands[:3]
    if slopes is not None:
        queries = queries.detach().requires_grad_()
    predicted_out = torch.vmap(query)(queries)
    loss = prediction(
        predicted_out.flatten(0, 1), dx[:3].flatten(0, 1), change.flatten(0, 1), motion_weight=motion_weight
    )
    estimate = predicted_out[..., 2].mean((2, 3))[:, :, None]
    if guidance in GAP_LOSSES:
        pair = pair_loss(estimate, 5 * change, guidance)
        if correction:
            reach, teacher = correction
            if reach == "rescaled":
                pair = pair / (3 * RADIUS**2)
            loss = loss + correction_loss(net.motor(y), queries, change, estimate / 5, reach, teacher)
    else:
        errors = estimate - 5 * change
        pair = 3 * errors.var(dim=0, unbiased=False).mean()
    if slopes is not None:
        (predicted,) = torch.autograd.grad(errors.sum() / 5, queries, create_graph=True)
        loss = loss + guidance_loss(net.motor(y), predicted, slopes[:3], guidance)
    point, chance = y[..., 5:7].mean((1, 2)).chunk(2, 1)
    return loss + pair + (point - 5 * change[0]).square().mean() + (chance.sigmoid() - win).square().mean()
