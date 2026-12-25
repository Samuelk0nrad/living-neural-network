"""Replay independent physical fits together, with one original batch per controller."""

from copy import copy
from dataclasses import replace

import torch

from . import coverage
from .cell import Loop
from .cuda_windows import CudaWindows, _Draw, _Update
from .lifetime_group import GroupLoop
from .ordinary_life import OrdinaryWindow
from .paired_batches import HALVES, TIMED
from .rigs import Rig


def _pack(draws):
    """Concatenate completed CPU draws. Never sample from the enlarged batch."""
    first = draws[0]
    env = copy(first.env)
    batch = first.cfg.batch
    for d in draws:
        if (
            d.j != first.j
            or d.side
            or type(d.env) is not type(env)
            or vars(d.env).keys() != vars(env).keys()
            or replace(d.cfg, seed=first.cfg.seed, stream=first.cfg.stream) != first.cfg
        ):
            raise ValueError("Expected complete matching physical windows")
    for name, x in vars(first.env).items():
        parts = [getattr(d.env, name) for d in draws]
        if torch.is_tensor(x):
            axis = int(name in TIMED)
            if x.shape[axis] != batch or any(y.shape != x.shape or y.dtype != x.dtype for y in parts):
                raise ValueError(f"Incompatible batch axis for {name}")
            setattr(env, name, torch.cat(parts, axis))
        elif any(y != x for y in parts):
            raise ValueError(f"Different physical settings for {name}")
    if not isinstance(env, Rig):
        env.batch = batch * len(draws)
    if isinstance(env, (Rig, OrdinaryWindow)):
        price, tape = env.price, env.draws
    else:
        price = torch.cat([d.price for d in draws])
        tape = torch.cat([d.draws for d in draws], dim=1)
    # Keep the original batch size for the local derivative clamp.
    return _Draw(first.j, first.cfg, env, price, tape)


class _GroupUpdate(_Update):
    def backward(self, net, parents, strength):
        net.zero_grad(set_to_none=False)
        count = len(net.members)
        loss, stats = self.slots[0].objective(net, parents, strength, groups=count)
        if loss.shape != (count,) or stats.shape != (5, count):
            raise ValueError("Expected one objective per controller")
        # Each independent scalar gets the same unit seed as a serial backward.
        loss.backward(torch.ones_like(loss))
        self.stats.copy_(stats.T)


def _teachers(net, parents, required):
    count = len(net.members)
    parents = (None,) * count if parents is None else tuple(parents)
    if len(parents) != count or any((p is not None) != required for p in parents):
        raise ValueError("Only retention schedules require one frozen teacher per controller")
    if not required:
        return None
    param = next(net.parameters())
    storage = {v.untyped_storage().data_ptr() for p in net.parameters() for v in (p, p.grad) if v is not None}
    for parent in parents:
        if (
            type(parent) is not Loop
            or parent.training
            or (parent.width, parent.attention, parent.change, parent.time_feature)
            != (net.width, net.attention, net.change, net.time_feature)
        ):
            raise ValueError("Expected matching frozen teachers")
        for p in parent.parameters():
            ptr = p.untyped_storage().data_ptr()
            if (
                p.requires_grad
                or p.grad is not None
                or p.device != param.device
                or p.dtype != param.dtype
                or ptr in storage
            ):
                raise ValueError("Each student and teacher must own separate parameters")
            storage.add(ptr)
    return GroupLoop(parents, frozen=True)


class GroupWindows(CudaWindows):
    """Return one row of five metrics per fit after independent backwards.

    The caller clips, schedules and steps each student separately. Reuse the
    serial capture, carry and restart rules. Split and Blended have two parts
    per fit, which this full-batch execution path deliberately rejects.
    """

    def __init__(self, models, configs, spec, *, parents=None, graph=True):
        configs = tuple(configs)
        # A CPU batch of eight gave identical metrics but different gradients
        # after packing. Keep the alignment of the registered 80-life fits.
        if any(c.batch % 16 for c in configs):
            raise ValueError("Grouped physical fits require a batch divisible by 16")
        net = GroupLoop(models)
        count = len(net.members)
        if len(configs) != count or len({c.stream for c in configs}) != count:
            raise ValueError("Need one independent stream per controller")
        cfg = configs[0]
        if (
            spec["case"] not in (*coverage.CONTROLS.values(), *coverage.GPU, *coverage.PILOT)
            or spec["case"] in HALVES
            or (net.width, net.attention, net.change, net.time_feature)
            != (cfg.width, bool(cfg.attention), cfg.change, False)
            or next(net.parameters()).dtype != torch.float32
            or cfg.pretrain
            or cfg.reuse
            or any(replace(c, seed=cfg.seed, stream=cfg.stream) != cfg for c in configs)
        ):
            raise ValueError("Expected compatible full-batch physical continuations")
        teachers = _teachers(net, parents, bool(spec.get("preserve")))
        super().__init__(net, cfg, spec, parent=teachers, graph=graph)
        # The inherited sampler owns the first stream. Only sample CPU tapes
        # on the others, with no additional CUDA graphs or device workspaces.
        self.others = [
            CudaWindows(
                net.members[i],
                configs[i],
                spec,
                parent=teachers.members[i] if teachers is not None else None,
                graph=False,
            )
            for i in range(1, count)
        ]

    def _parts(self, j):
        # Let the original scheduler map optimizer position to draw position
        # once, including Reversed and Alternating. Each stream has its own Rig.
        (first,) = super()._parts(j)
        draws = (first, *(other._draw(first.j) for other in self.others))
        return (_pack(draws),)

    def _program(self, parts):
        return _GroupUpdate(parts, self.device, stats_shape=(len(self.net.members), 5))
