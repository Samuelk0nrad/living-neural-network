"""On-policy self-imitation through changes to anonymous motor wires.

The same frozen controller observes the same states as the student. The data
generator knows both coordinate systems, so we can compare the two commands
in the original coordinates without showing the student a port identity.
"""

import torch


class Reference:
    """One frozen policy's detached history, kept across truncated windows."""

    def __init__(self, model, batch, shape, windows):
        self.model = model
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("A reference must stay frozen")
        self.carry = None
        if windows > 1:
            self.carry = model.mix_weight.new_zeros(batch * model.groups, shape.sensors, shape.motors, model.width)

    @torch.no_grad()
    def begin(self, x, u, visit):
        h = self.model.start(x, u)
        if self.carry is None:
            return h
        return torch.where(visit.age == 0, h, self.carry)

    @torch.no_grad()
    def command(self, env, state, packet, t):
        x, dx, r, dr, u, noise, elapsed, fee = packet
        # The command actually sent by the student on the previous packet.
        # Its arrival at a physical actuator is still subject to the queue.
        previous = env.transmit(u, t - 1)
        state, votes = self.model(state, x, dx, r, dr, previous, noise, elapsed, fee)
        return state, self.model.motor(votes)

    @torch.no_grad()
    def finish(self, state):
        if self.carry is not None:
            self.carry.copy_(state)

    @staticmethod
    def loss(env, student, target, spec, t, active=None):
        """Compare commands, with optional emphasis after a hidden wiring change.

        Skip conflicting labels when the vehicle is down and for two decisions
        at onset. With a one-packet delay the twins can still have identical
        observations then. Apply the same exclusions to the steady control.
        """
        delta = env.transmit(student, t) - target
        delay = t - env._switch_at
        near = (delay >= 2) & (delay < 14)
        observable = (delay < 0) | (delay >= 2)
        if active is not None:
            observable = observable & active[:, None]
        error = (delta.square() * observable).unflatten(0, (spec.g, spec.batch))
        return torch.stack((error.mean((1, 2)), (error * near.view(spec.g, spec.batch, 1)).mean((1, 2))), 1)
