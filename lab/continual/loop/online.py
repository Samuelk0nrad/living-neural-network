"""Learn to use spare calls while time passes. No action hierarchy or separate networks."""

from typing import NamedTuple

import torch

from .config import (
    BETWEEN,
    CORRECTIONS,
    COUPLING,
    CREDIT_WINDOWS,
    DEPTH_CREDIT,
    FULL_RATE,
    GAP_LOSSES,
    GUIDANCE,
    HISTORY,
    INTERVENTIONS,
    MEASURED,
    REPRICE,
    SENSITIVITY,
    SPARE,
)
from .learning import batch_mean, supervise


def memory_tape(clock, rng):
    """Reuse the two unused uniforms for each full-rate pair of packets."""
    if clock not in BETWEEN:
        return None
    counts = (rng.transpose(1, 2).reshape(-1, rng.shape[1], 1) * 3).long()
    if clock in ("hold", "hold_effects"):
        counts = counts[:1].expand_as(counts)
    return counts


def extra(net, h, out, x, r, u, noise, price, draw, cap, *, record=None):
    """Sample recurrent depth. The only hard bound is the arrival of another packet.

    q1 and q2 are the probabilities of reaching each incremental update. Using
    one uniform draw per packet gives the exact conditional stopping distribution.
    In the backward pass, linearize the future loss at the sampled state for the
    depth decision. Keep the actual state path for all other derivatives.
    """
    dx, blank = torch.zeros_like(x), torch.zeros_like(r)
    one, y = net(h, x, dx, r, blank, u, noise, blank, price)
    two, _ = net(one, x, dx, r, blank, u, noise, blank, price)
    q1 = out[..., 4].mean((1, 2))[:, None].sigmoid() * (cap >= 1)
    q2 = q1 * y[..., 4].mean((1, 2))[:, None].sigmoid() * (cap >= 2)
    take_one, take_two = draw < q1, draw < q2
    state = torch.where(take_two[:, None, None], two, torch.where(take_one[:, None, None], one, h))
    if record is None:
        state = state + (q1 - q1.detach())[:, None, None] * (one - h).detach()
        state = state + (q2 - q2.detach())[:, None, None] * (two - one).detach()
    else:
        # Replace only the derivative for choosing among these states.
        # Motor and memory gradients still follow the sampled trajectory.
        record((h.detach(), one.detach(), two.detach()), q1, q2)
    used = take_one.to(r.dtype) + take_two.to(r.dtype)
    # Report the realized fee and differentiate its exact conditional expectation.
    expected = q1 + q2
    return state, used + (expected - expected.detach())


def gain_loss(logit, delta, *, weighted=False):
    """Value of one more call in reward units or its gain-weighted sign.

    The weighted logistic loss uses both measured outcomes. The gradient
    of each example is bounded by the size of its gain. Irrelevant ties
    supply no update. There is no cost threshold at inference.
    """
    if weighted:
        return (torch.nn.functional.softplus(-delta.sign() * logit) * delta.abs()).mean() * 0.1
    return 4 * (0.025 * logit - delta).square().mean()


@torch.no_grad()
def measured_value(net, env, cfg, i, h, x, r, first, mid, early, price, rng, *, quotes=None):
    """Intervene on one request. Re-close both loops from the same real state.

    The difference includes later actions, the realized effect of pending
    motors, subsequent requests and their price. Both copies use exactly
    the same arrivals and random numbers. Only training can ask this question.
    """

    def follow(initial, z, x, r, first, mid, early):
        value = torch.zeros_like(r)
        world = previous = last = u = dt = None
        for at in range(i, i + 2 * cfg.fork, 2):
            draw, arrival = rng[at // 2].chunk(2, dim=1)
            fee = price if at == i or quotes is None else quotes[at // 2]
            if world is None:
                use = torch.full_like(r, initial)
            else:
                x = env.observe(world, at)
                z, y = net(z, x, x - previous, r, r - last, u, env.noise[at], dt, fee)
                first = env.issued(net.motor(y), at)
                mid, early = env.step(world, first, at)
                use = (draw < y[..., 4].mean((1, 2))[:, None].sigmoid()).to(r.dtype)
            fresh = arrival < cfg.availability
            reading = torch.where(fresh, env.observe(mid, at + 1), x)
            feedback = torch.where(fresh, env.feedback(early, at + 1), r)
            hh, more = net(z, reading, reading - x, feedback, feedback - r, first, env.noise[at], fresh * 0.5, fee)
            z = torch.lerp(z, hh, use[:, None, None])
            u = env.issued(torch.lerp(first, net.motor(more), use), at + 1)
            world, late = env.step(mid, u, at + 1)
            mean = 0.5 * (early + late)
            value = value + mean - cfg.cost * fee * use
            seen = use * fresh
            dt = 1.0 - 0.5 * seen
            previous = torch.lerp(x, reading, seen)
            last = torch.lerp(r, feedback, seen)
            r = env.feedback(torch.lerp(mean, late, seen), at + 2)
        return value

    common = h, x, r, first, mid, early
    return follow(1.0, *common) - follow(0.0, *common)


def paired_prices(net, env, cfg, i, world, before, packet, draws, logit, delta, *, quotes=None):
    """Revisit one history with a different price and measure both resulting trajectories.

    The physical state before this packet is fixed. The proposed command and the
    two subsequent branches are all recomputed. With a changing-price tape only
    the current price changes across replays. The policy sees each fee as it
    arrives. Only the local replay contributes a training gradient.
    """
    alternate = 1.0 - packet[-1]
    changed = (*(a.detach() for a in packet[:-1]), alternate)
    state, out = net(before.detach(), *changed)
    other = out[..., 4].mean((1, 2))[:, None]
    with torch.no_grad():
        u = env.issued(net.motor(out), i)
        mid, early = env.step(world, u, i)
        target = measured_value(
            net, env, cfg, i, state, changed[0], changed[2], u, mid, early, alternate, draws, quotes=quotes
        )
    loss = 0.5 * (gain_loss(logit, delta) + gain_loss(other, target))
    if cfg.clock in ("price_difference", "changing_price"):
        loss = loss + 8 * gain_loss(other - logit, target - delta)
    return loss


def live(net, env, recipe):
    """Train on freshly drawn prices, requests and delivery opportunities."""
    loss, stats, _, _ = trajectory(net, env, recipe)
    return loss, stats


class Boundary(NamedTuple):
    """Values at the interface between consecutive chunks of one simulated life."""

    world: tuple[torch.Tensor, ...]
    h: torch.Tensor
    previous: torch.Tensor
    u: torch.Tensor
    last: torch.Tensor
    r: torch.Tensor
    dt: torch.Tensor


def begin(net, env):
    world = env.start()
    previous = env.observe(world)
    zero = torch.zeros_like(env.elapsed)
    return Boundary(world, net.start(previous, env.u), previous, env.u, zero, zero, env.elapsed)


def trajectory(net, env, recipe, *, price=None, draws=None, entry=None, record=None, mimic=None, groups=1):
    """The first command always reaches the body. Any later update may change it.

    A physical visit consists of pairs of 40 ms intervals. One opportunity at
    the boundary of each pair is guaranteed. Another costs resources halfway
    through it. The sensor bus may or may not have a new packet at that instant.
    Training evaluates both paths densely for gradients. Deployment only runs
    the requested computation. The state transition is identical on every call.
    """
    if (entry is not None or record is not None) and recipe.clock != "online":
        raise ValueError("Only ordinary online training can continue across chunks")
    world, h, previous, u, last, r, dt = begin(net, env) if entry is None else entry
    if groups != 1 and (
        groups < 1
        or recipe.clock != "online"
        or len(r) != recipe.batch * groups
        or (mimic is not None and len(getattr(mimic.parent, "members", ())) != groups)
    ):
        raise ValueError("Independent fits require a full batch per ordinary online controller")
    history = h.detach() if recipe.clock in HISTORY else None
    if price is None:
        price = torch.rand_like(env.elapsed)
    shape = (recipe.steps // 2, len(r), 2)
    rng = torch.rand(shape, device=r.device) if draws is None else draws
    if rng.shape != shape or price.shape != env.elapsed.shape:
        raise ValueError("A quote per life and two draws per interval are required")
    writes = memory_tape(recipe.clock, rng)
    objective = BETWEEN.get(recipe.clock, recipe.clock)
    credit = None
    voluntary = recipe.clock in SPARE or recipe.clock in DEPTH_CREDIT
    if recipe.clock in FULL_RATE or voluntary:
        from .effect_learning import remember, supervise_effect

        # Consume the exact same tape in motor-only practice. None of its
        # alternative commands is ever simulated or given to the controller.
        alternatives = 2 * torch.rand((recipe.steps // 8, 5, *u.shape), device=r.device) - 1
        if voluntary:
            # One hardware budget per pair. Reuse untouched draws so that
            # subsequent physical worlds match the original return control.
            budget = alternatives[:, :4, :, 0].reshape(recipe.steps // 2, len(r), 1)
            limited = recipe.clock in SPARE and SPARE[recipe.clock][0]
            caps = ((budget + 1) * 1.5).long().clamp_max(2) if limited else torch.full_like(budget, 2)
            if recipe.clock in DEPTH_CREDIT:
                from .depth_learning import DepthCredit

                credit = DepthCredit(recipe, alternatives)
    quotes = torch.rand((recipe.steps // 2, len(r), 1), device=r.device) if recipe.clock == "changing_price" else None
    terms, powers, updates, losses = [], [], [], []
    decisions = []
    window = CREDIT_WINDOWS.get(recipe.clock)
    limit = recipe.bound / (recipe.steps * recipe.batch)

    def bounded(grad):
        return grad.clamp(-limit, limit)

    for i in range(0, recipe.steps, 2):
        if window and i and i % window == 0:
            # Cut every path to earlier decisions, including the body,
            # pending command, feedback and elapsed time. The values stay
            # unchanged. Every reward still contributes to the same loss.
            world = tuple(v.detach() for v in world)
            h, previous, u, last, r, dt = (v.detach() for v in (h, previous, u, last, r, dt))
        if quotes is not None:
            price = quotes[i // 2]
        x = env.observe(world, i)
        noise = env.noise[i]
        packet = x, x - previous, r, r - last, u, noise, dt, price
        before = h.detach()
        h, out = net(h, *packet)
        proposed = net.motor(out)
        first = env.issued(proposed, i)
        if limit and torch.is_grad_enabled():
            h.register_hook(bounded)
            first.register_hook(bounded)
        mid, early = env.step(world, first, i)
        detached_output = None
        if history is not None:
            # Reproduce the same state on a separate training graph. A
            # future miss can change how information is written now, but
            # cannot change a command or sensor to make it easier to predict.
            history, replayed = net(history, *(a.detach() for a in packet))
        if recipe.auxiliary and (i // 2) % recipe.local == 0:
            if history is None:
                z, y = net(before, *(a.detach() for a in packet))
            else:
                z, y = history, replayed
            detached_output = y
            judged, score = mid, early
            if env.variety in (5, 6):
                with torch.no_grad():
                    judged, score = env.step(world, proposed.detach(), i)
            if objective in INTERVENTIONS:
                mode, goal = COUPLING.get(objective, ("single", objective))
                losses.append(
                    supervise_effect(
                        net,
                        env,
                        world,
                        i,
                        z,
                        y,
                        x.detach(),
                        r.detach(),
                        proposed,
                        price,
                        alternatives[i // 8],
                        *INTERVENTIONS[objective],
                        weighting=SENSITIVITY.get(recipe.clock),
                        guidance=goal if goal in GUIDANCE or goal in GAP_LOSSES else None,
                        mode=mode,
                        correction=CORRECTIONS.get(recipe.clock),
                        writes=writes,
                    )
                )
            else:
                losses.append(
                    supervise(
                        net,
                        env,
                        world,
                        i,
                        z,
                        y,
                        x.detach(),
                        r.detach(),
                        proposed,
                        price,
                        noise,
                        judged,
                        score,
                        compare=bool(recipe.compare),
                        groups=groups,
                    )
                )

        if writes is not None:
            h = remember(net, h, x, r, first, noise, price, writes[i])
        request, packet_arrived = rng[i // 2].chunk(2, dim=1)
        if credit is not None:
            h, count = credit.update(net, h, out, x, r, first, noise, price, request, caps[i // 2], mid, early)
            updates.append(count)
        elif voluntary:
            h, count = extra(net, h, out, x, r, first, noise, price, request, caps[i // 2])
            updates.append(count)
        logit = out[..., 4].mean((1, 2))[:, None]
        p = logit.sigmoid()
        use = (request < p).to(r.dtype)
        if recipe.clock in FULL_RATE or voluntary:
            use = torch.ones_like(r)
        elif recipe.clock in MEASURED:
            # Compare the same physical time under both decisions. Fit the
            # gain in units of .025 reward, allowing the same readout to
            # express how much benefit would justify spending a call.
            if (i // 2) % recipe.fork == 0 and i + 2 * recipe.fork <= recipe.steps:
                delta = measured_value(net, env, recipe, i, h, x, r, first, mid, early, price, rng, quotes=quotes)
                estimate = logit
                if recipe.clock != "paired":
                    if detached_output is None:
                        _, detached_output = net(before, *(a.detach() for a in packet))
                    estimate = detached_output[..., 4].mean((1, 2))[:, None]
                if recipe.clock in REPRICE:
                    decisions.append(
                        paired_prices(net, env, recipe, i, world, before, packet, rng, estimate, delta, quotes=quotes)
                    )
                else:
                    decisions.append(gain_loss(estimate, delta, weighted=recipe.clock == "weighted_value"))
        else:
            use = use + (p - p.detach())
        fresh = packet_arrived < recipe.availability
        reading = torch.where(fresh, env.observe(mid, i + 1), x)
        feedback = torch.where(fresh, env.feedback(early, i + 1), r)
        midpoint = reading, reading - x, feedback, feedback - r, first, noise, fresh * 0.5, price
        revised, more = net(h, *midpoint)
        if history is not None:
            # These schedules always spend the call and take the reading.
            history, _ = net(history, *(a.detach() for a in midpoint))
        h = torch.lerp(h, revised, use[:, None, None])
        u = env.issued(torch.lerp(first, net.motor(more), use), i + 1)
        if mimic is not None:
            mimic(packet, midpoint, use, first, u)
        if limit and torch.is_grad_enabled():
            h.register_hook(bounded)
            u.register_hook(bounded)
        world, late = env.step(mid, u, i + 1)
        if writes is not None:
            h = remember(net, h, reading, feedback, u, noise, price, writes[i + 1])
        if credit is not None:
            h, count = credit.update(
                net, h, more, reading, feedback, u, noise, price, packet_arrived, caps[i // 2], world, late
            )
            updates.append(count)
        elif voluntary:
            h, count = extra(net, h, more, reading, feedback, u, noise, price, packet_arrived, caps[i // 2])
            updates.append(count)
        seen = use * fresh
        previous = torch.lerp(x, reading, seen)
        last = torch.lerp(r, feedback, seen)
        dt = 1.0 - 0.5 * seen
        mean = (early + late) * 0.5
        r = env.feedback(torch.lerp(mean, late, seen), i + 2)
        terms.extend((early, late))
        powers.extend((first.detach(), u.detach()))
        if not voluntary:
            updates.append(use)
    if record is not None:
        record(Boundary(world, h, previous, u, last, r, dt))
    returns = torch.stack(terms)
    # Each time slice contains consecutive batches of independent lives.
    # The local derivative bound above still uses one fit's original batch.
    gain = batch_mean(returns, groups, 1)
    aux = batch_mean(torch.stack(losses), groups, 1) if losses else torch.zeros_like(gain)
    spent = torch.stack(updates)
    fees = quotes if quotes is not None else price
    loss = recipe.auxiliary * aux - gain + recipe.cost * batch_mean(fees * spent, groups, 1)
    if decisions:
        loss = loss + torch.stack(decisions).mean()
    if credit is not None:
        loss = loss + credit.loss(net, env, price, rng)
    stats = torch.stack(
        (
            gain.detach(),
            batch_mean(returns[-8:], groups, 1).detach(),
            batch_mean(torch.stack(powers).square(), groups, 1),
            aux.detach(),
            batch_mean(spent.detach(), groups, 1),
        )
    )
    return loss, stats, returns.detach(), spent.detach()
