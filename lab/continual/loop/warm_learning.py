"""Training-only optimizer schedules. A single cell and its original parameter storage."""

from copy import copy
from dataclasses import replace

import torch

from .learning import teach


def release_scale(release, j, prefix):
    if prefix < 1 or j < 0:
        raise ValueError("Invalid training step")
    if release == "full":
        return 1.0
    if release == "freeze":
        return float(j >= prefix)
    if release == "ramp":
        return min(1.0, j / (2 * prefix - 1))
    raise ValueError("Unknown release schedule")


def practice_subset(env):
    """Reuse the first quarter of independent worlds, without drawing a second tape."""
    if env.variety != 2 or env.fast or env.batch % 4:
        raise ValueError("Rehearsal requires the original physics layout and divisible batch")
    sample = copy(env)
    sample.batch = env.batch // 4
    for name, value in vars(env).items():
        if isinstance(value, torch.Tensor):
            axis = 1 if name in ("noise", "commands") else 0
            if value.size(axis) != env.batch:
                raise ValueError(f"Unknown batch dimension for {name}")
            setattr(sample, name, value.narrow(axis, 0, sample.batch))
    return sample


def physical_loss(net, env, recipe):
    sample = practice_subset(env)
    physics = replace(recipe, batch=sample.batch, local=0, compare=0, replay=0, auxiliary=0)
    return teach(net, sample, physics, pretrain=True)[0]


class Updates:
    """Use nonoverlapping views so AdamW can genuinely leave selected rows untouched."""

    def __init__(self, net, recipe, lesson):
        self.release = lesson["release"]
        self.prefix = lesson["prefix"]
        self.weight = lesson["rehearsal"]
        if (
            recipe.depth != 1
            or recipe.pretrain
            or recipe.clock != "fixed"
            or recipe.variety != 2
            or recipe.fast
            or self.weight < 0
            or self.prefix >= recipe.updates
        ):
            raise ValueError("Invalid motor warm-up recipe")
        release_scale(self.release, 0, self.prefix)
        self.net = net
        self.motor = [p.detach()[:1] for p in net.read.parameters()]
        self.protected = [p.detach() for p in net.mix.parameters()] + [p.detach()[1:] for p in net.read.parameters()]
        self.optimizer = torch.optim.AdamW(
            [{"params": self.motor}, {"params": self.protected}],
            lr=recipe.lr,
            fused=net.read.weight.is_cuda,
        )
        self.factor = net.read.weight.new_zeros(())
        self.rehearsal = self._rehearse if self.weight else None

    def prepare(self, j):
        if self.weight:
            # One tensor for the captured graphs. Re-entering at a checkpoint
            # restores the correct coefficient even across the release boundary.
            self.factor.fill_(self.weight if j >= self.prefix else 0.0)

    def _rehearse(self, net, env, recipe):
        # Record both backward passes in the same graph. No extra optimizer step.
        (self.factor * physical_loss(net, env, recipe)).backward()

    def step(self, j, rate):
        scale = release_scale(self.release, j, self.prefix)
        self.optimizer.param_groups[0]["lr"] = rate
        self.optimizer.param_groups[1]["lr"] = rate * scale
        if scale:
            # Preserve the reduction order of the original trainer.
            norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            grads = [p.grad for p in self.net.mix.parameters()] + [p.grad[1:] for p in self.net.read.parameters()]
            for p, grad in zip(self.protected, grads, strict=True):
                p.grad = grad
        else:
            # No decay, no moment accumulation and no progress of the Adam
            # clock. Never remove the captured gradient buffers from the cell.
            for p in self.protected:
                p.grad = None
        for p, original in zip(self.motor, self.net.read.parameters(), strict=True):
            p.grad = original.grad[:1]
        if not scale:
            norm = torch.nn.utils.clip_grad_norm_(self.motor, 0.5)
        self.optimizer.step()
        return norm
