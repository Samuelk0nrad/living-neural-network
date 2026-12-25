"""Training-only opportunities to spend compute and assess a command on a private simulator copy."""

import torch


def deliberate(net, h, out, x, r, noise, price, budget, *, fixed=None):
    """Use one binary resource request per extra pass. No named behavioral options.

    A scheduled budget is a training control. For learned allocation a hard
    Bernoulli is used in the forward pass and its probability supplies a
    straight-through gradient. A visited state always has a motor output.
    """
    u = net.motor(out)
    active = torch.ones_like(r)
    spent = torch.zeros_like(r)
    masks = []
    for i, draw in enumerate(budget):
        if fixed is None:
            probability = out[..., 4].mean((1, 2))[:, None].sigmoid()
            request = (draw < probability).to(r.dtype)
            request = request + (probability - probability.detach())
            active = active * request
        else:
            active = fixed[i]
        masks.append(active.detach())
        spent = spent + active
        new_h, new_out = net(h, x, torch.zeros_like(x), r, torch.zeros_like(r), u, noise, torch.zeros_like(r), price)
        h = torch.lerp(h, new_h, active[:, None, None])
        out = torch.lerp(out, new_out, active[:, None, None])
        u = net.motor(out)
    return h, out, u, spent, masks


def batch_mean(x, groups, axis=0):
    """Reduce only within a fit, preserving the original contiguous reduction shape."""
    if groups == 1:
        return x.mean()
    if groups < 1 or x.shape[axis] % groups:
        raise ValueError("Expected equally sized independent batches")
    return torch.stack([part.contiguous().mean() for part in x.chunk(groups, dim=axis)])


def prediction(out, dx, dr, *, motion_weight=None, groups=1):
    ds = out[..., 1].mean(2)
    feedback = out[..., 2:4].mean((1, 2))
    error = feedback[:, :1] - dr * 5
    uncertainty = torch.nn.functional.softplus(feedback[:, 1:2]) - error.detach().abs()
    # Separate error targets keep variance from discounting the cost of a miss.
    motion = (ds - dx * 5).square()
    if motion_weight is not None:
        if motion_weight.shape != motion.shape or motion_weight.requires_grad:
            raise ValueError("A detached importance weight is required for every predicted reading")
        motion = motion * motion_weight
    return (
        batch_mean(motion, groups) + batch_mean(error.square(), groups) + 0.3 * batch_mean(uncertainty.square(), groups)
    )


def supervise(net, env, world, t, h, out, x, r, u, price, noise, next_world, after, *, compare, wait=None, groups=1):
    """Only training uses forked outcomes. The command has already been chosen."""
    zero = torch.zeros_like(r)
    _, forecast = net(h, x, torch.zeros_like(x), r, zero, u.detach(), noise, zero, price)
    dx = (env.observe(next_world, t + 1, clean=env.variety == 6) - x).detach()
    dr = (after - r).detach()
    loss = prediction(forecast, dx, dr, groups=groups)
    if not compare:
        return loss
    # Compare against an independently sampled command on identical physics.
    # Measure consequences before any change in the next decision can enter.
    other_u = env.commands[t]
    _, alternative = net(h, x, torch.zeros_like(x), r, zero, other_u, noise, zero, price)
    with torch.no_grad():
        other_state, other = env.step(world, other_u, t, wait=wait)
        alt_dx = env.observe(other_state, t + 1, clean=env.variety == 6) - x
        alt_dr = other - r
        difference = after - other
        win = 0.5 + 0.5 * difference.sign()
    alt_loss = prediction(alternative, alt_dx, alt_dr, groups=groups)
    effect = (forecast[..., 2] - alternative[..., 2]).mean((1, 2))[:, None]
    point, chance = out[..., 5:7].mean((1, 2)).chunk(2, 1)
    return (
        0.5 * (loss + alt_loss)
        + batch_mean((effect - 5 * difference).square(), groups)
        + batch_mean((point - 5 * dr).square(), groups)
        + batch_mean((chance.sigmoid() - win).square(), groups)
    )


@torch.no_grad()
def extra_return(net, env, recipe, world, step, h, out, reward, price, draws):
    """Intervene on one computation. Both futures get the same information opportunities.

    The action, hidden state and ensuing physical trajectory may all differ.
    Later decisions re-close the loop and use common random numbers. Net gain
    counts both the price and motor latency of *every* extra call in the window.
    """

    def follow(initial):
        state = world
        z, read, last = h, out, reward
        value = torch.zeros_like(last)
        previous = change = u = None
        for t in range(step, step + recipe.fork):
            x = env.observe(state, t)
            if previous is None:
                masks = [torch.full_like(last, initial)]
            else:
                z, read = net(z, x, x - previous, last, change, u, env.noise[t], env.since(t), price)
                masks = None
            z, _, u, spent, _ = deliberate(net, z, read, x, last, env.noise[t], price, draws[t], fixed=masks)
            u = env.issued(u, t)
            state, after = env.step(state, u, t, wait=recipe.wait * spent)
            value = value + env.interval(t) * after - recipe.cost * price * spent
            observed = env.feedback(after, t + 1)
            previous, change, last = x, observed - last, observed
        return value

    return follow(1.0) - follow(0.0)


def teach(net, env, recipe, *, pretrain):
    """One physical trajectory, one parameter set. Optional detached replay shares all weights."""
    world = env.start()
    prev_u = env.u
    h = net.start(env.observe(world), prev_u)
    history = h
    zero = torch.zeros_like(env.elapsed)
    reward = zero
    dr = zero
    dx = torch.zeros_like(env.sign)
    rewards, power, losses, charges, usage = [], [], [], [], []
    allocation = []
    limit = recipe.bound / (recipe.steps * recipe.batch)

    def bounded(grad):
        return grad.clamp(-limit, limit)

    dynamic = not pretrain and recipe.clock != "fixed"
    price = torch.rand_like(zero) if dynamic else env.price
    extra = recipe.depth - 1 if not pretrain else 0
    draws = torch.rand((recipe.steps, extra, len(zero), 1), device=zero.device)
    for t in range(recipe.steps):
        x = env.observe(world, t)
        if recipe.local:
            history = h.detach()
        packet = (x, dx, reward, dr, prev_u, env.noise[t], env.since(t), price)
        h, out = net(h, *packet)
        masks = []
        wait = None
        if extra:
            scheduled = None
            if recipe.clock == "random":
                scheduled = (draws[t] < 0.5).to(reward.dtype).cumprod(0)
            elif recipe.clock == "fixed":
                scheduled = torch.ones_like(draws[t])
            elif recipe.clock == "forked":
                logit = out[..., 4].mean((1, 2))[:, None]
                p = logit.sigmoid()
                # During practice mix the current allocation with randomized
                # exposure to both budgets. There is no forced mix on deployment.
                scheduled = [(draws[t, 0] < 0.15 + 0.7 * p).to(p.dtype)]
                if t + recipe.fork <= recipe.steps and t % recipe.fork == 0:
                    gain = extra_return(net, env, recipe, world, t, h, out, reward, price, draws)
                    neg_entropy = p * logit - torch.nn.functional.softplus(logit)
                    allocation.append((0.01 * neg_entropy - gain * p).mean())
            h, out, u, spent, masks = deliberate(net, h, out, x, reward, env.noise[t], price, draws[t], fixed=scheduled)
            charges.append(spent * price * recipe.cost)
            usage.append(spent.detach())
            if recipe.wait:
                wait = recipe.wait * spent
        else:
            u = env.commands[t] if pretrain else net.motor(out)
        proposed = u
        u = env.issued(u, t)
        if not pretrain and limit > 0 and torch.is_grad_enabled():
            # Limit the influence of a singular trajectory before summing
            # gradients across bodies. No change to the forward dynamics.
            h.register_hook(bounded)
            u.register_hook(bounded)
        next_world, after = env.step(world, u, t, wait=wait)
        if pretrain or recipe.auxiliary and (not recipe.local or t % recipe.local == 0):
            feature, readout, view, feedback = h, out, x, reward
            if recipe.replay and not pretrain:
                # The same cell sees an identical tape. No prediction loss
                # gradient can pass through earlier physical actions to make
                # the body easier to predict. There is no second optimizer.
                history, readout = net(history, *(z.detach() for z in packet))
                view, feedback = x.detach(), reward.detach()
                if extra:
                    history, readout, _, _, _ = deliberate(
                        net, history, readout, view, feedback, env.noise[t], price, draws[t], fixed=masks
                    )
                feature = history
            judged, score = next_world, after
            if recipe.compare and not pretrain and env.variety in (5, 6):
                # Exogenous overrides are part of the simulated trajectory.
                # Score the model's own proposal with the override removed.
                with torch.no_grad():
                    judged, score = env.step(world, proposed.detach(), t, wait=wait)
            else:
                proposed = u
            losses.append(
                supervise(
                    net,
                    env,
                    world,
                    t,
                    feature,
                    readout,
                    view,
                    feedback,
                    proposed,
                    price,
                    env.noise[t],
                    judged,
                    score,
                    compare=bool(recipe.compare and not pretrain),
                    wait=wait,
                )
            )
        dx = env.observe(next_world, t + 1) - x
        observed = env.feedback(after, t + 1)
        dr = observed - reward
        rewards.append(after)
        power.append(u.detach())
        reward, prev_u, world = observed, u, next_world
    returns = torch.stack(rewards)
    gain = (returns * env.periods).mean() / env.periods.mean() if env.fast else returns.mean()
    aux = torch.stack(losses).mean() if losses else gain.new_zeros(())
    total = aux if pretrain else recipe.auxiliary * aux - gain
    if charges:
        total = total + torch.stack(charges).mean()
    if allocation:
        total = total + torch.stack(allocation).mean()
    mean_extra = torch.stack(usage).mean() if usage else gain.new_zeros(())
    stats = torch.stack(
        (gain.detach(), returns[-8:].mean().detach(), torch.stack(power).square().mean(), aux.detach(), mean_extra)
    )
    return total, stats
