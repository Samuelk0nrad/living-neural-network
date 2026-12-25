"""Additional exchangeable paths inside the same recurrent state. Training only."""

import torch

from .learning import prediction


def expand(motor, sensors):
    """Repeat one motor vector per hypothesis over its anonymous sensor ports."""
    b, k, m = motor.shape
    return motor[:, :, None].expand(b, k, sensors, m).reshape(b, k * sensors, m)


def separate(net, out, paths):
    b, rows, m, d = out.shape
    return net.motor(out.reshape(b * paths, rows // paths, m, d)).reshape(b, paths, m)


def one_more(net, h, out, x, r, noise, price, paths, *, detach=False):
    # The current candidate of each hypothesis is another input to the
    # very same cell. The next update can attend to any sensor of any path.
    commands = separate(net, out, paths)
    if detach:
        commands = commands.detach()
    zero = torch.zeros_like(r)
    return net(h, x, torch.zeros_like(x), r, zero, expand(commands, x.shape[1] // paths), noise, zero, price)


def supervise(net, env, world, t, before, packet, paths, *, detach=False):
    """Teach a predictive meaning for the candidate inputs without choosing a winner."""
    h, out = net(before.detach(), *(x.detach() for x in packet))
    x, _, r, _, _, noise, _, price = packet
    b, ns = x.shape
    sensors = ns // paths
    _, forecast = one_more(net, h, out, x.detach(), r.detach(), noise, price, paths, detach=detach)
    with torch.no_grad():
        candidates = separate(net, out, paths)
        outcomes = [env.step(world, c, t) for c in candidates.unbind(1)]
        consequences = torch.stack([env.observe(w, t + 1) for w, _ in outcomes], 1)
        dx = (consequences - x[:, :sensors][:, None]).flatten(0, 1)
        scores = torch.stack([v for _, v in outcomes], 1)
        dr = (scores - r[:, None]).flatten(0, 1)
        _, alt = env.step(world, env.commands[t], t)
        win = 0.5 + 0.5 * (scores - alt[:, None]).sign()
    pred = forecast.reshape(b * paths, sensors, *forecast.shape[2:])
    point, chance = out.reshape(b * paths, sensors, *out.shape[2:])[..., 5:7].mean((1, 2)).chunk(2, 1)
    return (
        prediction(pred, dx, dr)
        + (point - 5 * dr).square().mean()
        + (chance.sigmoid() - win.flatten(0, 1)).square().mean()
    )


def explore(net, env, recipe):
    """Paths share all matrices and an attention pool. Their random inputs differ.

    During training some budgets are assigned at random for coverage. A
    fraction of time can also be spent revising under the learned request.
    All calls have valid action outputs. No foreign policy labels the moves.
    """
    k, b, n, m, steps = recipe.fork, recipe.batch, env.sensors, recipe.motors, recipe.steps
    world = env.start()
    x = env.observe(world).repeat(1, k)
    u = env.u
    h = net.start(x, u)
    r = last = torch.zeros_like(env.elapsed)
    previous = x
    price = torch.rand_like(r)
    random = torch.rand(steps, recipe.depth - 1, b, 1, device=x.device)
    tape = 2 * torch.rand(steps, b, k, m, device=x.device) - 1
    terms, costs, power, losses = [], [], [], []
    limit = recipe.bound / (b * steps)

    def bounded(grad):
        return grad.clamp(-limit, limit)

    for t in range(steps):
        x = env.observe(world, t).repeat(1, k)
        noise = expand(tape[t], n)
        packet = x, x - previous, r, r - last, u[:, None, :].expand_as(noise), noise, env.elapsed, price
        if recipe.auxiliary and t % recipe.local == 0:
            losses.append(supervise(net, env, world, t, h, packet, k, detach=recipe.clock == "detached"))
        h, out = net(h, *packet)
        active = torch.ones_like(r)
        for draw in random[t]:
            prob = out[..., 4].mean((1, 2))[:, None].sigmoid()
            # Randomized practice retains all depth choices. Execution
            # later samples the learned probability without this mix.
            prob = 0.12 + 0.76 * prob
            active = active * ((draw < prob).to(r.dtype) + (prob - prob.detach()))
            costs.append(active)
            new_h, new_out = one_more(net, h, out, x, r, noise, price, k)
            h = torch.lerp(h, new_h, active[:, None, None])
            out = torch.lerp(out, new_out, active[:, None, None])
        u = net.motor(out)
        if limit and torch.is_grad_enabled():
            h.register_hook(bounded)
            u.register_hook(bounded)
        world, score = env.step(world, u, t)
        terms.append(score)
        power.append(u.detach())
        previous, last, r = x, r, env.feedback(score, t + 1)
    scores = torch.stack(terms)
    gain = scores.mean()
    spent = torch.stack(costs).reshape(steps, recipe.depth - 1, b, 1).sum(1)
    aux = torch.stack(losses).mean() if losses else gain.new_zeros(())
    total = recipe.auxiliary * aux - gain + recipe.cost * (spent * price).mean()
    return total, torch.stack(
        (
            gain.detach(),
            scores[-8:].mean().detach(),
            torch.stack(power).square().mean(),
            aux.detach(),
            spent.mean().detach(),
        )
    )
