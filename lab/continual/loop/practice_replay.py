"""Train the existing controller on complete visits from its own earlier weights.

The simulator runs each start twice, once per snapshot. Only the recorded
packet and the action actually issued at that instant are visible in replay.
Return can select an entire training example. It never enters the policy.
"""

import hashlib
from dataclasses import dataclass

import torch

from . import pulse
from .screen_archive import replay_receipt


@dataclass(frozen=True)
class Examples:
    # [source, life, packet, fields] and [source, life]
    tape: torch.Tensor
    returns: torch.Tensor

    def sources(self, selection, batch=None):
        count = self.returns.shape[1]
        alternate = torch.arange(count, device=self.tape.device) % 2
        if selection == "either":
            return alternate
        if selection in ("better", "shifted"):
            best = torch.where(self.returns[0] == self.returns[1], alternate, self.returns.argmax(0))
            if selection == "better":
                return best
            if type(batch) is not int or batch < 2 or count % batch:
                raise ValueError("A shifted comparison requires whole batches of at least two visits")
            # Move only the choice of snapshot, never a packet or its action.
            # Each update consumes exactly the same number of visits per source.
            return best.view(-1, batch).roll(1, 1).flatten()
        if selection == "pooled":
            scores = self.returns.double().sum(dim=1)
            return torch.where(scores[0] == scores[1], alternate, scores.argmax().expand_as(alternate))
        if selection == "older":
            return torch.zeros_like(alternate)
        if selection == "recent":
            return torch.ones_like(alternate)
        raise ValueError("Invalid source of training histories")


@torch.no_grad()
def record(snapshots, source, steps):
    """Leave actions, queues and observations on each model's own trajectory."""
    if snapshots.groups != 2 or any(p.requires_grad for p in snapshots.parameters()):
        raise ValueError("Replay needs two frozen models")
    env = pulse.replicate(source, 2)
    world = env.start()
    x = last_x = env.observe(world)
    r = last_r = torch.zeros_like(env.elapsed)
    previous = env.u
    h = snapshots.start(x, previous)
    price, dt = torch.full_like(r, 0.25), torch.full_like(r, 0.5)
    active = getattr(env, "packet_active", None)
    packets, rewards = [], []
    for t in range(steps):
        packet = x, x - last_x, r, r - last_r, previous, env.noise[t - t % 2], dt if t else env.elapsed, price
        h, out = snapshots(h, *packet)
        command = snapshots.motor(out)
        mask = active(world).reshape_as(r).to(r) if active else torch.ones_like(r)
        packets.append(torch.cat((*packet, command, mask), 1))
        world, value = env.step(world, command, t)
        rewards.append(value)
        last_x, last_r, previous = x, r, command
        x, r = env.observe(world, t + 1), env.feedback(value, t + 1)
    return Examples(
        torch.stack(packets, 1).unflatten(0, (2, -1)),
        torch.stack(rewards).mean(0).reshape(2, -1),
    )


def examples(snapshots, shape, count, steps, seed):
    """Generate small batches and put equal start indices next to each other."""
    device = snapshots.mix_weight.device
    torch.manual_seed(seed)
    chunks = []
    for start in range(0, count, 64):
        source = pulse.generate(shape, min(64, count - start), steps, device)
        chunks.append(record(snapshots, source, steps))
    data = Examples(*(torch.cat([getattr(c, name) for c in chunks], 1) for name in ("tape", "returns")))
    if not torch.isfinite(data.returns).all() or not torch.isfinite(data.tape).all():
        raise FloatingPointError("Nonfinite demonstration")
    receipt = replay_receipt(
        seed,
        [shape.family, shape.sensors, shape.motors],
        steps,
        data.returns.tolist(),
        hashlib.sha256(data.tape.cpu().numpy().tobytes()).hexdigest(),
    )
    if receipt["older"] != int((data.sources("better") == 0).sum()):
        raise RuntimeError("Device and receipt disagree about replay selection")
    return data, receipt


class Replay:
    """One stream per practice shape with independent, truncated learner memory."""

    def __init__(self, models, cfg, shape, windows, data):
        self.batch, self.steps, self.windows = cfg.batch, cfg.steps, windows
        self.sensors, self.motors = shape.sensors, shape.motors
        self.cursor = data.tape.new_zeros((), dtype=torch.long)
        self.count = data.tape.shape[1]
        if self.count % self.batch or data.tape.shape[2] != windows * self.steps:
            raise ValueError("Need whole replay batches and windows")
        self.sources = torch.stack([data.sources(lesson.replay_source, self.batch) for lesson in cfg.lessons])
        self.weight = data.tape.new_tensor([lesson.replay for lesson in cfg.lessons])
        self.tape = data.tape.flatten(0, 1).unflatten(1, (windows, self.steps)).flatten(0, 1)
        self.carry = data.tape.new_zeros(self.batch * models.groups, self.sensors, self.motors, models.width)

    def reset(self):
        self.cursor.zero_()

    def loss(self, models):
        # A tensor cursor survives capture. Do not consume any draws from the
        # on-policy simulation, even in a zero-weight row beside an intervention.
        age = self.cursor % self.windows
        start = (self.cursor // self.windows * self.batch) % self.count
        ids = torch.arange(self.batch, device=start.device) + start
        source = self.sources.index_select(1, ids)
        offset = ((source * self.count + ids) * self.windows + age).reshape(-1)
        rows = self.tape.index_select(0, offset)
        s, m = self.sensors, self.motors
        state = torch.where(age == 0, 0.0, self.carry)
        losses = []
        for record in rows.unbind(1):
            *packet, target, active = record.split((s, s, 1, 1, m, m, 1, 1, m, 1), 1)
            state, out = models(state, *packet)
            losses.append(pulse.grouped((models.motor(out) - target).square() * active, models.groups))
        self.carry.copy_(state.detach())
        self.cursor.add_(1)
        return (torch.stack(losses).mean(0) * self.weight).sum()
