"""Train the existing request coordinate from realized effects of zero, one and two memory writes.

The three continuations exist only during training. Real actions and the
sampled state trajectory have exactly the same forward pass as Metered.
"""

import torch


def contribution(probabilities, gains, *, exchange=False):
    """Derivative of a categorical expectation with the three continuations held fixed.

    probabilities[t] contains p and p*q, the probabilities of reaching
    each write. gains omits the current fee, which already gets its exact
    conditional derivative at every packet. Return zero in the forward pass.
    """
    delta = gains.detach().diff(dim=0).movedim(0, -1).squeeze(1).to(probabilities)
    if exchange:
        # Neighbours have the same intervention time and layout.
        delta = delta.reshape(-1, 2, 2).flip(1).reshape_as(delta)
    return -((probabilities - probabilities.detach()) * delta).sum(-1).mean()


class DepthCredit:
    def __init__(self, recipe, alternatives):
        self.steps = recipe.steps
        self.cost = recipe.cost
        self.exchange = recipe.clock == "depth_exchange"
        # This draw is already present and unused in the Metered control.
        # Pair adjacent lives to form a time-matched reassignment control.
        uniform = (alternatives[0, 4, ::2, :1] + 1) * 0.5
        self.at = (uniform * recipe.steps).long().clamp_max(recipe.steps - 1).repeat_interleave(2, 0)
        self.frames = []
        self.probabilities = []

    def update(self, net, h, out, x, r, u, noise, price, draw, cap, world, reward):
        from .online import extra

        def record(states, p, pq):
            self.probabilities.append(torch.cat((p, pq), 1))
            self.frames.append((states, tuple(v.detach() for v in (*world, x, r, u, reward))))

        return extra(net, h, out, x, r, u, noise, price, draw, cap, record=record)

    @torch.no_grad()
    def outcomes(self, net, env, price, rng, *, inspect=False):
        """Reclose each intervention until the end of the original 64-packet training life.

        Every batch has a fixed number of operations for graph capture. A
        life before its selected time contributes nothing. At that time we
        overwrite ALL shadow inputs with the original physical trajectory
        and each of its three possible memory states. No later reset occurs.
        """
        from .online import extra

        if len(self.frames) != self.steps:
            raise ValueError("A full training trajectory is required")
        budget = torch.full_like(price, 2)
        charge = self.cost * price.double()

        # Keep each branch in the original batch geometry. Parallelising
        # across depths changes the reduction order of some matrix products.
        # A tiny discrepancy can accumulate over 63 subsequent decisions.
        def follow(depth):
            log = []
            total = torch.zeros_like(charge)
            for t in range(1, self.steps):
                states, values = self.frames[t - 1]
                if t == 1:
                    z = states[depth]
                    inputs = values
                else:
                    start = self.at == t - 1
                    z = torch.where(start[:, None, None], states[depth], z)
                    inputs = tuple(torch.where(start, v, prev) for v, prev in zip(values, inputs, strict=True))
                noise = env.noise[t - t % 2]
                coin = rng[t // 2, :, t % 2 : t % 2 + 1]
                *world, x, r, u, reward = inputs
                reading = env.observe(world, t)
                feedback = env.feedback(reward, t)
                h, out = net(z, reading, reading - x, feedback, feedback - r, u, noise, env.since(t), price)
                command = env.issued(net.motor(out), t)
                current, score = env.step(world, command, t)
                z, calls = extra(net, h, out, reading, feedback, command, noise, price, coin, budget)
                inputs = (*current, reading, feedback, command, score)
                total = total + torch.where(self.at < t, score.double() - charge * calls, 0.0)
                if inspect:
                    log.append((command, score, calls, z))
            return total, log

        sums, logs = zip(*(follow(depth) for depth in range(3)), strict=True)
        if inspect:
            records = [
                tuple(torch.stack(field) for field in zip(*step, strict=True)) for step in zip(*logs, strict=True)
            ]
            return torch.stack(sums), records
        return torch.stack(sums)

    def loss(self, net, env, price, rng):
        # The reward objective is an average over packets. Sampling one
        # packet uniformly cancels the 1 / steps factor. Use a SUM of
        # subsequent outcomes and do not divide by the suffix length.
        probabilities = torch.stack(self.probabilities, 1)
        selected = probabilities.gather(1, self.at[:, :, None].expand(-1, 1, 2)).squeeze(1)
        return contribution(selected, self.outcomes(net, env, price, rng), exchange=self.exchange)
