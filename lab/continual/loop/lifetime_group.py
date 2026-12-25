"""Batch independent lifetime fits while retaining each original model and objective."""

from copy import copy
from dataclasses import replace

import torch
from torch import nn

from . import lifetime, online
from . import lifetime_training as training
from .cell import Loop


class GroupLoop(Loop):
    """Run the same cell over consecutive batches, splitting only the three affine calls."""

    def __init__(self, models, *, frozen=False):
        # Reuse the members' actual layers, parameters and gradient storage.
        # Constructing another Loop would also advance the random generator.
        nn.Module.__init__(self)
        self.members = nn.ModuleList(models)
        if len(self.members) < 2 or any(type(m) is not Loop for m in self.members):
            raise ValueError("Expected at least two independent Loop controllers")
        shapes = {(m.width, m.attention, m.change, m.time_feature) for m in self.members}
        if len(shapes) != 1:
            raise ValueError("All controllers need the same architecture")
        self.width, self.attention, self.change, self.time_feature = shapes.pop()
        params = [p for model in self.members for p in model.parameters()]
        if len({(p.device, p.dtype) for p in params}) != 1 or any(p.requires_grad == frozen for p in params):
            raise ValueError("Expected the same training status, device and dtype")
        if frozen:
            if any(m.training for m in self.members) or any(p.grad is not None for p in params):
                raise ValueError("Frozen groups require untouched references in evaluation mode")
            self.eval()
        buffers = params + [p.grad for p in params if p.grad is not None]
        if len({p.untyped_storage().data_ptr() for p in buffers}) != len(buffers):
            raise ValueError("Each controller must own its parameters and gradients")

    def _apply_members(self, name, x):
        if len(x) % len(self.members):
            raise ValueError("Each controller needs the same number of lives")
        parts = x.chunk(len(self.members))
        return torch.cat([getattr(m, name)(p) for m, p in zip(self.members, parts, strict=True)])

    def mix(self, x):
        return self._apply_members("mix", x)

    def read(self, x):
        return self._apply_members("read", x)

    def _attention_logits(self, h):
        return self._apply_members("_attention_logits", h)


_TIMED_BODY = {"noise", "commands", "periods", "retention", "responses", "impulse"}
_TIMED_FRAME = {"noise", "commands", "draws"}


def _pack(tapes):
    """Concatenate after sampling. A frame adds one dimension before any time axis."""
    first = tapes[0]
    base = copy(first.base)
    batch = base.batch
    for tape in tapes[1:]:
        if vars(base).keys() != vars(tape.base).keys() or first.frames.keys() != tape.frames.keys():
            raise ValueError("Lifetime tapes need identical fields across fits")

    def join(parts, axis):
        if parts[0].shape[axis] != batch or any(t.shape != parts[0].shape for t in parts[1:]):
            raise ValueError("Incompatible lifetime tape shapes")
        return torch.cat(parts, dim=axis)

    for name, value in vars(base).items():
        if isinstance(value, torch.Tensor):
            setattr(base, name, join([getattr(t.base, name) for t in tapes], int(name in _TIMED_BODY)))
    base.batch *= len(tapes)
    frames = {}
    for name in first.frames:
        parts = [t.frames[name] for t in tapes]
        if name == "donor":
            # Exchange is a permutation *within* one fit's original lives.
            parts = [part + lane * batch for lane, part in enumerate(parts)]
        frames[name] = join(parts, 1 + int(name in _TIMED_FRAME))
    return training.Tape(base, frames, join([t.price for t in tapes], 0))


class GroupBatch:
    """Accumulate one update per model. The caller clips and steps each one separately.

    Layouts can share a graph pool when replayed serially on one stream. All
    cross-chunk values and gradients have storage outside the captured graph.
    """

    def __init__(self, models, jobs, *, graph=True, pool=None, stream=None):
        self.net = GroupLoop(models)
        self.jobs = tuple(jobs)
        self.count = len(self.net.members)
        if len(self.jobs) != self.count:
            raise ValueError("Need one job per controller")
        self.cfg = cfg = self.jobs[0][0]
        if (
            (self.net.width, self.net.attention, self.net.change, self.net.time_feature)
            != (cfg.width, bool(cfg.attention), cfg.change, False)
            or cfg.pretrain
            or cfg.reuse
            or (cfg.sensors, cfg.motors, cfg.variety) not in cfg.batches()
            or any(replace(c, seed=cfg.seed, stream=cfg.stream) != cfg for c, _ in self.jobs)
        ):
            raise ValueError("Expected one compatible lifetime layout and training recipe")
        param = next(self.net.parameters())
        self.device = param.device
        if (
            param.dtype != torch.float32
            or (graph and self.device.type != "cuda")
            or (not graph and (pool is not None or stream is not None))
        ):
            raise ValueError("Use float32 controllers and CUDA for graph capture")
        self.tape = self.sample(0).to(self.device)
        self.index = torch.zeros(1, device=self.device, dtype=torch.long)
        self.total = torch.zeros(self.count, 5, device=self.device)
        first = online.begin(self.net, self.tape.base)
        # Some starting fields point at the same tensor, or directly into
        # the tape. Each output must have its own persistent destination.
        self.old = online.Boundary(tuple(v.clone() for v in first.world), *(v.clone() for v in first[1:]))
        self.graph = None
        if graph:
            with torch.cuda.device(self.device):
                self._capture(pool, stream)

    def sample(self, update):
        return _pack([training.sample(cfg, case, update) for cfg, case in self.jobs])

    def _capture(self, pool, stream):
        for p in self.net.parameters():
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        self._gradients = [(p, p.grad) for p in self.net.parameters()]
        self._caller = torch.cuda.current_stream()
        if stream is None:
            stream = torch.cuda.Stream()
        if stream.device != self.device or stream == self._caller:
            raise ValueError("Capture requires a side stream on the controller device")
        stream.wait_stream(self._caller)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.index.zero_()
                self.backward()
        self._caller.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=pool, stream=stream):
            self.backward()

    def backward(self):
        env, entry, draws = training.enter(self.net, self.tape, self.index, self.old)
        saved = []
        loss, stats, _, _ = online.trajectory(
            self.net,
            env,
            self.cfg,
            price=self.tape.price,
            draws=draws,
            entry=entry,
            record=saved.append,
            groups=self.count,
        )
        if loss.shape != (self.count,) or stats.shape != (5, self.count):
            raise ValueError("Expected independent per-fit objectives and statistics")
        # Unit derivative per objective. Averaging over fits or chunks here
        # would change which gradients reach the trajectory's local clamps.
        loss.backward(torch.ones_like(loss))
        with torch.no_grad():
            for dest, src in zip(training.values(self.old), training.values(saved[0]), strict=True):
                dest.copy_(src)
            self.total.add_(stats.T)
            self.index.add_(1)

    def __call__(self, update):
        if self.graph is not None:
            if torch.cuda.current_stream(self.device) != self._caller:
                raise RuntimeError("Run all lifetime graphs serially on their original stream")
            for p, grad in self._gradients:
                if p.grad is not grad:
                    p.grad = grad
        self.tape.copy_(self.sample(update))
        self.index.zero_()
        self.total.zero_()
        self.net.zero_grad(set_to_none=False)
        for _ in range(lifetime.PARTS):
            if self.graph is None:
                self.backward()
            else:
                self.graph.replay()
        for p in self.net.parameters():
            p.grad.div_(lifetime.PARTS)
        return self.total / lifetime.PARTS
