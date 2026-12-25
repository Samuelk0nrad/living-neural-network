"""Learn per-path continuation while the already issued command moves the body.

The extra state dimension holds exchangeable possible futures. Receipts of
real evidence always use the most recent *actual* action and observation.
Only the private training loss simulates alternatives.
"""

import torch

from .branches import expand, separate
from .config import CONDITIONED, GROUNDED, HORIZONS, PACKETS, RETURN_SPANS
from .learning import prediction


def conditioned_forecast(net, h, out, x, r, noise, price, k, sent, *, detach=False):
    """Re-read an available motor command on a private copy of the same state."""
    b, n = len(x), x.shape[1] // k
    motors = separate(net, out, k) if sent is None else sent[:, None].expand(-1, k, -1)
    if detach:
        motors = motors.detach()
    feedback = r[:, :, None, None].expand(b, k, n, 1).reshape(b, k * n, 1)
    _, estimate = net(
        h,
        x,
        torch.zeros_like(x),
        feedback,
        torch.zeros_like(feedback),
        expand(motors, n),
        noise,
        torch.zeros_like(price)[:, None],
        price,
    )
    return estimate


def advance(net, h, out, x, r, noise, price, k, *, detach=False, sent=None, freeze_inputs=False, forecast=None):
    """Use one update's predicted consequences as the next update's inputs."""
    b, rows = x.shape
    n = rows // k
    estimated = out if forecast is None else forecast
    dx = estimated[..., 1].mean(-1) / 5
    dr = estimated[..., 2].reshape(b, k, -1).mean(-1) / 5
    if freeze_inputs:
        # A controlled training intervention. The control objective may still
        # shape h but cannot change these two forecasts as a private code.
        dx, dr = dx.detach(), dr.detach()
    proposed = separate(net, out, k) if sent is None else sent[:, None].expand(-1, k, -1)
    if detach:
        proposed = proposed.detach()
    next_x, next_r = x + dx, r + dr

    def repeat(v):
        return v[:, :, None, None].expand(b, k, n, 1).reshape(b, rows, 1)

    state, readout = net(
        h, next_x, dx, repeat(next_r), repeat(dr), expand(proposed, n), noise, torch.zeros_like(price)[:, None], price
    )
    return state, readout, next_x, next_r


def relative_loss(predicted, measured):
    """Emphasize small within-state differences, removing a shared offset."""
    residual = predicted - measured
    centered = residual - residual.mean(1, keepdim=True)
    return torch.nn.functional.smooth_l1_loss(100 * centered, torch.zeros_like(centered))


@torch.no_grad()
def matched_return(env, worlds, initial, at, span):
    """Continue all branches with identical random actions for a fixed time."""
    total = initial
    for j in range(1, span):
        steps = [env.step(w, env.commands[at + j], at + j) for w in worlds]
        worlds = [w for w, _ in steps]
        total = total + torch.cat([r for _, r in steps], dim=1)
    return total / span


def labels(
    net, env, world, t, before, packet, paths, depth, *, prefix=False, relative=False, span=1, conditioned=False
):
    """Score each successive hypothetical command on its own physical branch.

    We copy the history once, with the physical gradient detached. Rejected
    outcomes are loss targets only. No simulated future observations are
    teacher-forced into the recurrent state.
    """
    packet = tuple(v.detach() for v in packet)
    x, _, r, _, _, noise, _, price = packet
    r = r.expand(-1, paths)
    b, ns = x.shape
    h, out = net(before.detach(), *packet)
    worlds = [world] * paths
    losses = []
    for j in range(depth):
        with torch.no_grad():
            sent = net.motor(out) if prefix and j == 0 else None
            commands = separate(net, out, paths) if sent is None else sent[:, None].expand(-1, paths, -1)
            outcomes = [env.step(w, c, t + j) for w, c in zip(worlds, commands.unbind(1), strict=True)]
            # The alternative comparison starts from the same reached state.
            alternatives = torch.cat([env.step(w, env.commands[t + j], t + j)[1] for w in worlds], 1)
            worlds = [w for w, _ in outcomes]
            scores = torch.cat([v for _, v in outcomes], 1)
            targets = matched_return(env, worlds, scores, t + j, span) if span > 1 else scores
            true_x = torch.cat([env.observe(w, t + j + 1, clean=True) for w in worlds], 1)
            dx = (true_x - x).reshape(b * paths, -1)
            dr = (scores - r).reshape(b * paths, 1)
            win = 0.5 + 0.5 * (scores - alternatives).sign()
        forecast = (
            conditioned_forecast(net, h, out, x, r, noise, price, paths, sent, detach=True) if conditioned else out
        )
        pred = forecast.reshape(b * paths, ns // paths, *out.shape[2:])
        # The direct readout always describes the immediate interval. Only
        # the forecast re-entering the cell changes horizon in these tests.
        point, chance = out.reshape_as(pred)[..., 5:7].mean((1, 2)).chunk(2, 1)
        change = (targets - r).reshape(b * paths, 1) if span > 1 else dr
        losses.append(
            prediction(pred, dx, change)
            + (point - 5 * dr).square().mean()
            + (chance.sigmoid() - win.reshape(b * paths, 1)).square().mean()
        )
        if relative:
            estimated = r + pred[..., 2].mean((1, 2)).reshape(b, paths) / 5
            losses[-1] = losses[-1] + 0.5 * relative_loss(estimated, targets)
        if j + 1 < depth:
            h, out, x, r = advance(net, h, out, x, r, noise, price, paths, detach=True, sent=sent, forecast=forecast)
    return torch.stack(losses).mean()


def practice(net, env, cfg):
    """Each real cycle has an immediate output and a chance of a packet at 40 ms."""
    if cfg.clock in PACKETS:
        return irregular(net, env, cfg)
    b, k, n, m, steps = cfg.batch, cfg.fork, cfg.sensors, cfg.motors, cfg.steps
    world = env.start()
    previous = env.observe(world).repeat(1, k)
    u = env.u
    h = net.start(previous, u)
    price = torch.rand_like(env.elapsed)
    last = r = torch.zeros_like(price)
    dt = env.elapsed
    device = h.device
    # For the depth comparison both arms draw the same full tape and
    # supervise four predictions. Only the usable depth differs.
    label_depth = 4 if cfg.clock in HORIZONS else cfg.depth
    extra = torch.rand((steps // 2, label_depth - 1, b, k), device=device)[:, : cfg.depth - 1]
    arrivals = torch.rand((steps // 2, b, 1), device=device)
    noise = 2 * torch.rand(steps // 2, b, k, m, device=device) - 1
    continuous = cfg.clock == "continuous"
    prefix = cfg.clock in GROUNDED
    returns = cfg.clock in RETURN_SPANS
    conditioned = cfg.clock in CONDITIONED
    coverage = cfg.clock in ("coverage", "relative") or returns
    # Keep label times identical even when the outcome window is short.
    needed = label_depth + (max(RETURN_SPANS.values()) - 1 if returns else 0)
    after_packet = torch.rand_like(extra) if continuous else None
    if cfg.clock in HORIZONS:
        explore = torch.rand((steps // 2, 1, b, 1), device=device)
        if coverage:
            # Training only. Expose one quarter of opportunities to a
            # complete rollout. Do not charge a request gradient for these.
            extra = torch.where(explore < 0.25, -1.0, extra)
    terms, energy, usage, losses = [], [], [], []
    limit = cfg.bound / (steps * b)

    def bounded(grad):
        return grad.clamp(-limit, limit)

    def project(h, out, x, r, z, draws, command, available):
        # A continuing path cannot change the motor command already issued.
        # For a common prefix every trajectory first models that same action.
        imagined_x, imagined_r = x, r.expand(-1, k)
        active = available.expand(-1, k)
        for j, draw in enumerate(draws):
            p = out[..., 4].reshape(b, k, -1).mean(-1).sigmoid()
            p = 0.1 + 0.8 * p
            gradient = p - p.detach()
            if coverage:
                gradient = gradient * (draw >= 0)
            active = active * ((draw < p).to(r.dtype) + gradient)
            usage.append(active)
            a = active[:, :, None].expand(b, k, n).reshape(b, k * n)
            sent = command if j == 0 and prefix else None
            forecast = (
                conditioned_forecast(net, h, out, imagined_x, imagined_r, z, price, k, sent) if conditioned else None
            )
            hh, yy, xx, rr = advance(
                net,
                h,
                out,
                imagined_x,
                imagined_r,
                z,
                price,
                k,
                sent=sent,
                freeze_inputs=cfg.clock == "isolated",
                forecast=forecast,
            )
            h = torch.lerp(h, hh, a[:, :, None, None])
            out = torch.lerp(out, yy, a[:, :, None, None])
            imagined_x = torch.lerp(imagined_x, xx, a)
            imagined_r = torch.lerp(imagined_r, rr, active)
        return h, out

    for i in range(0, steps, 2):
        x = env.observe(world, i).repeat(1, k)
        z = expand(noise[i // 2], n)
        packet = x, x - previous, r, r - last, u[:, None, :].expand_as(z), z, dt, price
        if cfg.auxiliary and (i // 2) % cfg.local == 0 and i + needed <= steps:
            losses.append(
                labels(
                    net,
                    env,
                    world,
                    i,
                    h,
                    packet,
                    k,
                    label_depth,
                    prefix=prefix,
                    relative=cfg.clock == "relative" or returns,
                    span=RETURN_SPANS.get(cfg.clock, 1),
                    conditioned=conditioned,
                )
            )
        h, out = net(h, *packet)
        first = net.motor(out)
        if limit and torch.is_grad_enabled():
            h.register_hook(bounded)
            first.register_hook(bounded)
        mid, early = env.step(world, first, i)
        # No packet from the actual middle state has been delivered yet.
        h, out = project(h, out, x, r, z, extra[i // 2], first, torch.ones_like(r))
        # Any new measurement goes through the same transition before
        # the next motor command. The packet clock is external.
        fresh = (arrivals[i // 2] < cfg.availability).to(r.dtype)
        sensor = env.observe(mid, i + 1).repeat(1, k)
        feedback = env.feedback(early, i + 1)
        hh, yy = net(
            h, sensor, sensor - x, feedback, feedback - r, first[:, None].expand_as(z), z, env.elapsed * 0.5, price
        )
        h = torch.lerp(h, hh, fresh[:, None, None])
        out = torch.lerp(out, yy, fresh[:, None, None])
        u = net.motor(out)
        if limit and torch.is_grad_enabled():
            h.register_hook(bounded)
            u.register_hook(bounded)
        world, late = env.step(mid, u, i + 1)
        if continuous:
            # The immediate correction is already sent. More private steps
            # may now start from that measurement, on the same hidden state.
            h, _ = project(h, out, sensor, feedback, z, after_packet[i // 2], u, fresh)
        previous = torch.lerp(x, sensor, fresh)
        last = torch.lerp(r, feedback, fresh)
        dt = 1.0 - 0.5 * fresh
        r = env.feedback(torch.lerp((early + late) * 0.5, late, fresh), i + 2)
        terms.extend((early, late))
        energy.extend((first.detach(), u.detach()))
    gain = torch.stack(terms)
    spent = torch.stack(usage).reshape(steps // 2, -1, b, k).sum(1).mean(-1, keepdim=True)
    aux = torch.stack(losses).mean() if losses else gain.new_zeros(())
    total = cfg.auxiliary * aux - gain.mean() + cfg.cost * (spent * price).mean()
    return total, torch.stack(
        (
            gain.mean().detach(),
            gain[-8:].mean().detach(),
            torch.stack(energy).square().mean(),
            aux.detach(),
            spent.mean().detach(),
        )
    )


def irregular(net, env, cfg):
    """Expose the same state to unannounced packets after 20, 40, 60 or 80 ms.

    Only the simulator knows when a packet is about to arrive. Each spare
    20 ms slot allows one private step. A new measurement preempts any
    remaining work at the boundary. All paths share the same real command.
    """
    t, b, n, m, k = cfg.steps, cfg.batch, cfg.sensors, cfg.motors, cfg.fork
    device = env.u.device
    gaps = torch.randint(1, 5, (t, b, 1), device=device)
    env.set_periods(0.25 * gaps)
    # Slicing a common tape makes the random worlds and first path comparable.
    noise = 2 * torch.rand(t, b, 3, m, device=device)[:, :, :k] - 1
    price = torch.rand_like(env.elapsed)
    draws = torch.rand(t, 3, b, 3, device=device)[:, :, :, :k]
    cover = torch.rand(t, b, 1, device=device) < 0.25
    world = env.start()
    x = env.observe(world).repeat(1, k)
    h = net.start(x, env.u)
    last = r = torch.zeros_like(price)
    u = env.u
    terms, energy, usage, losses = [], [], [], []
    limit = cfg.bound / (t * b)

    def bounded(grad):
        return grad.clamp(-limit, limit)

    for i in range(t):
        new = env.observe(world, i).repeat(1, k)
        z = expand(noise[i], n)
        packet = new, new - x, r, r - last, u[:, None, :].expand_as(z), z, env.since(i), price
        if i % cfg.local == 0 and i + cfg.depth <= t:
            losses.append(labels(net, env, world, i, h, packet, k, cfg.depth, prefix=True))
        h, out = net(h, *packet)
        u = net.motor(out)
        if limit and torch.is_grad_enabled():
            h.register_hook(bounded)
            u.register_hook(bounded)
        # Motor command is irrevocable. Until the next packet, these paths
        # can only use their internal state and data they already observed.
        pos, feedback = new, r.expand(-1, k)
        active = torch.ones_like(feedback)
        spent = torch.zeros_like(r)
        for j in range(3):
            p = out[..., 4].reshape(b, k, -1).mean(-1).sigmoid()
            request = (draws[i, j] < p).to(p.dtype) + (p - p.detach())
            request = torch.where(cover[i], 1.0, request)
            active = active * request * (gaps[i] > j + 1)
            spent = spent + active.mean(1, keepdim=True)
            a = active[:, :, None].expand(b, k, n).reshape(b, k * n)
            forecast = torch.zeros_like(out) if cfg.clock == "packets_latent" else out
            hh, yy, xx, rr = advance(
                net, h, out, pos, feedback, z, price, k, sent=u if j == 0 else None, forecast=forecast
            )
            h = torch.lerp(h, hh, a[:, :, None, None])
            out = torch.lerp(out, yy, a[:, :, None, None])
            pos = torch.lerp(pos, xx, a)
            feedback = torch.lerp(feedback, rr, active)
        world, score = env.step(world, u, i)
        x, last, r = new, r, env.feedback(score, i + 1)
        terms.append(score)
        energy.append(u.detach().square().mean())
        usage.append(spent)
    values = torch.stack(terms)
    # Equal weight per unit of physical time within a life.
    gain = (values * env.periods).sum(0) / env.periods.sum(0)
    aux = torch.stack(losses).mean()
    spent = torch.stack(usage).mean(0)
    loss = cfg.auxiliary * aux - gain.mean() + cfg.cost * (price * spent).mean()
    return loss, torch.stack(
        (
            gain.mean().detach(),
            values[-8:].mean().detach(),
            torch.stack(energy).mean(),
            aux.detach(),
            spent.mean().detach(),
        )
    )
