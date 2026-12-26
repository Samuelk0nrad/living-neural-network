"""Replay the physical practice objective on device using the original CPU tapes."""

from copy import copy
from dataclasses import dataclass, replace

import torch

from . import coverage, online, rigs
from .config import Recipe
from .ordinary_life import OrdinaryWindow
from .paired_batches import HALVES, ORDERS, PairedBatches, _half
from .preserve import Mimic


@dataclass(frozen=True)
class _Draw:
    j: int
    cfg: Recipe
    env: object
    price: torch.Tensor
    draws: torch.Tensor
    side: int = 0

    def half(self, side):
        return _Draw(
            self.j,
            self.cfg,  # Keep the original batch size for trajectory's derivative bound.
            _half(self.env, side),
            self.price.chunk(2)[side],
            self.draws.chunk(2, dim=1)[side],
            side,
        )


def _blank(state):
    # begin() intentionally shares constants, including the two zero rewards.
    # At the next boundary these fields can all differ.
    return online.Boundary(tuple(torch.empty_like(x) for x in state.world), *(torch.empty_like(x) for x in state[1:]))


@torch.no_grad()
def _copy_state(target, source):
    for dst, src in zip((*target.world, *target[1:]), (*source.world, *source[1:]), strict=True):
        dst.copy_(src)


class _Slot:
    """Fixed addresses for one full batch or one side of a joint backward."""

    def __init__(self, draw, device):
        self.cfg = draw.cfg
        self.env = copy(draw.env)
        self.rig = isinstance(self.env, rigs.Rig)
        self.carry = self.rig or isinstance(self.env, OrdinaryWindow)
        self.entry = self.exit = None
        # A world can have fifty small tensors. Pack by dtype on the host
        # instead of issuing a separate host-to-device copy for each field.
        groups = {}
        for key, x in vars(draw.env).items():
            if torch.is_tensor(x):
                groups.setdefault(x.dtype, []).append(key)
        self.packs = []
        for dtype, keys in groups.items():
            sizes = [getattr(draw.env, k).numel() for k in keys]
            buffer = torch.empty(sum(sizes), dtype=dtype, device=device)
            for name, view in zip(keys, buffer.split(sizes), strict=True):
                setattr(self.env, name, view.view_as(getattr(draw.env, name)))
            self.packs.append((keys, buffer))
        if self.carry:
            self.price, self.draws = self.env.price, self.env.draws
        else:
            self.price = torch.empty_like(draw.price, device=device)
            self.draws = torch.empty_like(draw.draws, device=device)

    @torch.no_grad()
    def load(self, net, draw, saved):
        for keys, buffer in self.packs:
            tape = torch.cat([getattr(draw.env, k).reshape(-1) for k in keys])
            buffer.copy_(tape, non_blocking=True)
        if self.carry:
            state = online.begin(net, self.env) if saved is None else saved
            if self.entry is None:
                self.entry, self.exit = _blank(state), _blank(state)
            _copy_state(self.entry, state)
        else:
            self.price.copy_(draw.price, non_blocking=True)
            self.draws.copy_(draw.draws, non_blocking=True)

    def objective(self, net, parent, strength, *, groups=1):
        keep = []
        mimic = Mimic(parent) if strength and not self.rig else None
        loss, stats, _, _ = online.trajectory(
            net,
            self.env.following(self.entry) if isinstance(self.env, OrdinaryWindow) else self.env,
            self.cfg,
            price=self.price,
            draws=self.draws,
            entry=self.entry,
            record=keep.append if self.carry else None,
            mimic=mimic,
            groups=groups,
        )
        if mimic is not None:
            loss = loss + strength * mimic.penalty(groups=groups)
        if self.carry:
            _copy_state(self.exit, keep[0])
        return loss, stats


class _Update:
    """Capture one layout once. No temporary graph allocation survives backward."""

    def __init__(self, parts, device, *, stats_shape=(5,)):
        self.slots = tuple(_Slot(part, device) for part in parts)
        self.stats = torch.empty(stats_shape, device=device, dtype=parts[0].price.dtype)
        self.graph = None

    def backward(self, net, parent, strength):
        net.zero_grad(set_to_none=False)
        loss, stats = self.slots[0].objective(net, parent, strength)
        if len(self.slots) == 2:
            other, metrics = self.slots[1].objective(net, parent, strength)
            loss, stats = (loss + other) * 0.5, (stats + metrics) * 0.5
        loss.backward()
        self.stats.copy_(stats)

    def capture(self, args, pool, stream, *, warmup):
        # Warm-up only writes the independent exit and gradient buffers. The
        # incoming boundary, CPU random stream and optimizer never advance here.
        caller = torch.cuda.current_stream()
        stream.wait_stream(caller)
        if warmup:
            # One warm-up per trainer initializes the kernels. A second eager
            # backward after capture would need a separate activation arena
            # alongside the shared graph pool (over 5 GiB at batch 1024).
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.backward(*args)
            caller.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool, stream=stream):
            self.backward(*args)


class CudaWindows:
    """A single scheduler for all layouts. The caller clips and steps the optimizer.

    The noncaptured path can also run on CPU to check the schedules and packing
    against the original trainer without requiring a graphics device.
    """

    def __init__(self, net, recipe, spec, *, parent=None, graph=True):
        self.net = net
        self.device = next(net.parameters()).device
        self.case = spec["case"]
        self.period = 8 if self.case in coverage.ORDERS else 4
        self.updates = recipe.updates
        if (
            spec != coverage.setting(self.case)
            or recipe.clock != "online"
            or recipe.updates % self.period
            or bool(spec.get("preserve")) != (parent is not None)
            or parent is net
            or (graph and self.device.type != "cuda")
        ):
            raise ValueError("Invalid physical practice schedule, parent or capture device")
        if self.case in coverage.RESTARTS:
            # The optimizer owns the ramp. The matching world schedule is Lag.
            self.case = "lag"
            spec = coverage.setting(self.case)
        if self.case in coverage.ORDERS:
            # Reuse the Lag layout construction and the split-batch checks.
            self.batches = PairedBatches(net, recipe, self.case).batches
        else:
            sizes = recipe.batches()
            layouts = {
                (s, m, v): rigs.Windows(net, replace(recipe, sensors=s, motors=m, variety=v), spec, parent=parent)
                for s, m, v in dict.fromkeys(sizes)
            }
            self.batches = tuple(layouts[size] for size in sizes)
        self.args = net, parent, spec.get("preserve", 0.0)
        self.next_step = None
        self.entries = [None, None]
        self.pair = None
        self.programs = {}
        self.graph = graph
        if graph:
            # All layouts accumulate into the same addresses. Keep every input,
            # output and gradient outside the shared temporary workspace.
            for p in net.parameters():
                if p.requires_grad and p.grad is None:
                    p.grad = torch.zeros_like(p)
            self.gradients = tuple((p, p.grad) for p in net.parameters() if p.requires_grad)
            with torch.cuda.device(self.device):
                self.caller = torch.cuda.current_stream()
                self.stream = torch.cuda.Stream()
                self.pool = torch.cuda.graph_pool_handle()

    def _draw(self, j):
        batch = self.batches[j % len(self.batches)]
        env, _ = batch.draw(j)
        cfg = batch.step_cfg
        if env is batch.rig or batch.continuing:
            return _Draw(j, cfg, env, env.price, env.draws)
        # online.trajectory draws these after constructing the ordinary world.
        price = torch.rand_like(env.elapsed)
        draws = torch.rand(cfg.steps // 2, len(env.u), 2, device="cpu")
        return _Draw(j, cfg, env, price, draws)

    def _parts(self, j):
        base = j - j % 8
        if self.case in ORDERS:
            return (self._draw(base + ORDERS[self.case][j % 8]),)
        if self.case not in HALVES:
            return (self._draw(j),)
        draw, side = base + (j % 8) // 2, j % 2
        if self.case == "split":
            full = self._draw(draw + 4 * side)
            return full.half(0), full.half(1)
        if side == 0:
            self.pair = self._draw(draw), self._draw(draw + 4)
        parts = tuple(full.half(side) for full in self.pair)
        if side:
            self.pair = None
        return parts

    def _program(self, parts):
        return _Update(parts, self.device)

    def _execute(self, program):
        if not self.graph:
            program.backward(*self.args)
            return
        with torch.cuda.device(self.device):
            for p, grad in self.gradients:
                if p.grad is not grad:
                    p.grad = grad
            if program.graph is None:
                program.capture(self.args, self.pool, self.stream, warmup=len(self.programs) == 1)
            program.graph.replay()

    def __call__(self, j):
        if self.graph and torch.cuda.current_stream(self.device) != self.caller:
            raise ValueError("Shared graph workspace requires serial replay on the original stream")
        if not 0 <= j < self.updates or (j % self.period if self.next_step is None else j != self.next_step):
            raise ValueError("Resume on a complete practice group and run consecutive updates")
        parts = self._parts(j)
        key = tuple((type(d.env), d.cfg, len(d.env.u)) for d in parts)
        if key not in self.programs:
            self.programs[key] = self._program(parts)
        program = self.programs[key]
        for slot, draw in zip(program.slots, parts, strict=True):
            slot.load(self.net, draw, self.entries[draw.side])
        self._execute(program)
        for slot, draw in zip(program.slots, parts, strict=True):
            if slot.carry:
                # Blended revisits the same graph with the other half next.
                # Neither half may retain a reference to the shared exit.
                state = None if draw.j % 4 == 3 else rigs.boundary(slot.exit, self.case)
                if state is None:
                    self.entries[draw.side] = None
                else:
                    if self.entries[draw.side] is None:
                        self.entries[draw.side] = _blank(state)
                    _copy_state(self.entries[draw.side], state)
        self.next_step = j + 1
        return program.stats.clone()
