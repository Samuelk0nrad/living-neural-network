"""Training-only motor retention on the student's own familiar-world histories."""

import math
from copy import deepcopy

import torch

from . import online
from .learning import batch_mean
from .practice import Practice


def freeze(net):
    """Call after loading the initial file, before restoring any interrupted student."""
    parent = deepcopy(net).eval().requires_grad_(False)
    parent.zero_grad(set_to_none=True)
    return parent


class Mimic:
    """Replay the student's delivered packets with a fixed parent and fresh memory."""

    def __init__(self, parent):
        if parent.training or any(p.requires_grad for p in parent.parameters()):
            raise ValueError("The reference must be frozen")
        self.parent = parent
        self.h = None
        self.errors = []

    @torch.no_grad()
    def targets(self, packet, midpoint, use):
        # Both packets include the student's previous command, even when the
        # teacher would have chosen differently. Never advance a second world.
        if self.h is None:
            self.h = self.parent.start(packet[0], packet[4])
        h, out = self.parent(self.h, *packet)
        first = self.parent.motor(out)
        revised, more = self.parent(h, *midpoint)
        # The student's sampled schedule decides which hypothetical midpoint
        # updates actually enter the parent's history and motor target.
        self.h = torch.lerp(h, revised, use[:, None, None])
        second = torch.lerp(first, self.parent.motor(more), use)
        return first, second

    def __call__(self, packet, midpoint, use, first, second):
        a, b = self.targets(packet, midpoint, use)
        self.errors.extend(((first - a).square(), (second - b).square()))

    def penalty(self, *, groups=1):
        # The time axis contains two errors per command interval. Every
        # reference is paired only with the corresponding student's lives.
        return batch_mean(torch.stack(self.errors), groups, 1)


def live(net, parent, env, cfg, strength):
    """Retain the ordinary online objective and statistics, with one optional penalty.

    The fixed targets have no gradients. The issued commands keep their ordinary
    gradients through the student, including earlier physics and sample decisions.
    """
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("Expected a finite nonnegative retention weight")
    if not strength:
        return online.live(net, env, cfg)
    if not isinstance(env, Practice) or cfg.clock != "online" or env.variety != 4 or parent is net:
        raise ValueError("Expected ordinary online practice and a separate frozen reference")
    mimic = Mimic(parent)
    loss, stats, _, _ = online.trajectory(net, env, cfg, mimic=mimic)
    return loss + strength * mimic.penalty(), stats
