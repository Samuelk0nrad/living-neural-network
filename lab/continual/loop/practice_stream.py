"""Keep a physical visit running across updates with truncated gradients.

A stream is strictly a training aid. Each controller still has its ordinary private
state and issues every command itself. The public controller and its files never
contain a stream. The buffers have stable addresses for CUDA graph replay.
"""

from copy import copy

import torch

from . import pulse


class Visit:
    """One sequence of fresh windows or an uninterrupted longer visit.

    Choose the complete exogenous tape at the first window. Subsequent windows
    discard the newly drawn alternative tape so that the graph, random budget and
    other experiments do not depend on a particular policy or a fall.
    """

    def __init__(self, source, net, steps, windows, *, restart=False):
        if type(windows) is not int or windows < 2 or steps < 2 or steps % 2:
            raise ValueError("Continued practice needs multiple windows of complete command pairs")
        if len(source.commands) < windows * steps:
            raise ValueError("The source must contain the complete physical visit")
        self.steps = steps
        self.windows = windows
        self.restart = restart
        self.age = torch.zeros((), device=source.u.device, dtype=torch.long)
        self.tensors = {k: torch.zeros_like(v) for k, v in vars(source).items() if isinstance(v, torch.Tensor)}
        env = pulse.replicate(source, net.groups)
        world = env.start()
        x, r, u = env.observe(world), env.elapsed, env.u
        self.carry = tuple(torch.zeros_like(v) for v in (*world, x, r, x, r, u, net.start(x, u)))

    def reset(self):
        """Discard warmup visits before update zero, including after CUDA capture."""
        self.age.zero_()

    @torch.no_grad()
    def window(self, drawn):
        """Keep all wiring and physics. Translate packet-relative events exactly once."""
        env = copy(drawn)
        first = self.age == 0
        start = self.age * self.steps
        length = len(drawn.commands) - (self.windows - 1) * self.steps
        indices = torch.arange(length, device=start.device) + start
        for key, buffer in self.tensors.items():
            value = torch.where(first, getattr(drawn, key), buffer)
            buffer.copy_(value)
            if key in {"noise", "commands", "periods", "responses"}:
                value = value.index_select(0, indices)
            elif key == "draws":
                value = value.index_select(0, torch.arange(length // 2, device=start.device) + start // 2)
            elif key in {"switch", "_switch_at"}:
                # Goal switches use equality. A hidden transmission change
                # persists once its relative onset is zero or negative.
                value = value - start
            elif key == "change":
                # A drive change, once it occurs, persists for the rest of the life.
                value = torch.where(value < 0, value, (value - start).clamp_min(0))
            setattr(env, key, value)
        if self.restart and "other" in self.tensors and "switch" in self.tensors:
            # A fresh physical start still uses the goal in force at this
            # absolute index. A switch on this packet fires in step().
            clock = self.tensors["switch"]
            env.goal = torch.where((clock >= 0) & (clock < start), env.other, env.goal)
        env.steps = length
        return env

    def begin(self, world, *packet):
        first = self.age == 0
        current = tuple(torch.where(first, x, old) for x, old in zip((*world, *packet), self.carry, strict=True))
        return (current[: len(world)], *current[len(world) :])

    @torch.no_grad()
    def finish(self, world, *packet):
        if not self.restart:
            for old, x in zip(self.carry, (*world, *packet), strict=True):
                old.copy_(x)
        self.age.add_(1).remainder_(self.windows)
