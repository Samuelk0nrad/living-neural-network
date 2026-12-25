"""One optimizer update over complete simulated streams, without stale hidden states."""

from copy import copy
from dataclasses import dataclass

import torch

from . import lifetime, online
from .practice import Practice

EVENTS = (
    "x",
    "switched",
    "target",
    "drift",
    "change",
    "consequence",
    "occlusion",
    "length",
    "commands",
    "noise",
)


@dataclass
class Tape:
    base: Practice
    frames: dict[str, torch.Tensor]
    price: torch.Tensor

    def tensors(self):
        yield self.price
        for source in (vars(self.base), self.frames):
            yield from (v for v in source.values() if isinstance(v, torch.Tensor))

    def copy_(self, other):
        for dest, src in zip(self.tensors(), other.tensors(), strict=True):
            dest.copy_(src, non_blocking=True)

    def to(self, device):
        base = copy(self.base)
        for k, v in vars(base).items():
            if isinstance(v, torch.Tensor):
                setattr(base, k, v.to(device))
        return Tape(base, {k: v.to(device) for k, v in self.frames.items()}, self.price.to(device))


def sample(cfg, case, update):
    """The CPU generates identical bodies and external events for every treatment."""
    b, t, n = cfg.batch, cfg.steps, lifetime.PARTS
    if (
        cfg.clock != "online"
        or cfg.variety != 4
        or cfg.fast != 1
        or t != lifetime.STEPS
        or not 0 <= update < cfg.updates
    ):
        raise ValueError("Expected ordinary online training in the matched world stream")
    seed = 100000 * cfg.stream + update
    reset = lifetime.restarts(case, b, seed + 50000)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        opts = {"sensors": cfg.sensors, "motors": cfg.motors, "device": "cpu", "variety": cfg.variety, "fast": cfg.fast}
        base = Practice(b, t, **opts)
        events = Practice(n * b, t, **opts, stabilize=base.near.repeat(n, 1))
        frames = {}
        for name in EVENTS:
            v = getattr(events, name)
            if name in ("noise", "commands"):
                frames[name] = v.reshape(t, n, b, cfg.motors).transpose(0, 1).contiguous()
            else:
                frames[name] = v.reshape(n, b, -1)
        # Reversals persist across a chunk boundary, including one where
        # the controller and physical initial state are being reset.
        sign = torch.where(frames["change"] >= 0, -1.0, 1.0)
        frames["sign"] = torch.cat((torch.ones_like(sign[:1]), torch.cumprod(sign[:-1], 0)), 0)
        frames["reset"] = torch.from_numpy(reset).unsqueeze(-1)
        frames["draws"] = torch.rand(n, t // 2, b, 2)
        if case in lifetime.COMPANION:
            frames["clear"] = torch.from_numpy(
                lifetime.restarts("s64" if case == "clear" else "s4096", b, seed + 50000)
            ).unsqueeze(-1)
            if case == "exchange":
                frames["donor"] = torch.from_numpy(lifetime.donors(b, seed + 70000))
        return Tape(base, frames, torch.rand(b, 1))


def _choose(mask, fresh, old):
    return torch.where(mask.view(len(mask), *([1] * (fresh.ndim - 1))), fresh, old)


def enter(net, tape, index, old):
    """A physical reset starts a new position, with the original orientation.

    The external world includes the target, prices, control directions,
    disturbances and occlusions. Its trajectory is independent of every
    reset. Each body reuses its original starting angle so that resetting
    a stationary actuator does not give it a newly sampled motor map.
    """
    frame = {name: value.index_select(0, index)[0] for name, value in tape.frames.items()}
    env = copy(tape.base)
    for name in EVENTS:
        setattr(env, name, frame[name])
    env.axes = env.axes * frame["sign"][:, :, None]
    env.goal = torch.where(index == 0, env.goal, old.world[4])
    # Reflect a drift component only if it would otherwise take the goal
    # outside the box this chunk. After a jump targets are at most .85
    # from the origin per axis, with drift at most .576 per chunk.
    outside = (env.goal + 0.5 * lifetime.STEPS * env.drift).abs() > 1.6
    env.drift = torch.where(outside, -env.drift, env.drift)
    fresh = online.begin(net, env)
    reset = frame["reset"]
    world = tuple(_choose(reset, a, b) for a, b in zip(fresh.world, old.world, strict=True))
    entry = online.Boundary(world, *(_choose(reset, a, b) for a, b in zip(fresh[1:], old[1:], strict=True)))
    if "clear" in frame:
        carried = old.h.index_select(0, frame["donor"]) if "donor" in frame else old.h
        entry = entry._replace(h=_choose(frame["clear"], fresh.h, carried))
    return env, entry, frame["draws"]


def values(state):
    return (*state.world, *state[1:])


class StreamBatch:
    """Capture one 64-tick section and replay it 64 times under fixed weights."""

    def __init__(self, net, cfg, device, graph, spec):
        if spec != lifetime.setting(spec["case"]):
            raise ValueError("Unexpected lifetime boundaries")
        self.case = spec["case"]
        self.net = net
        self.cfg = cfg
        self.tape = sample(cfg, self.case, 0).to(device)
        self.index = torch.zeros(1, device=device, dtype=torch.long)
        self.total = torch.zeros(5, device=device)
        # Avoid aliasing repeated zero buffers in the initial state.
        first = online.begin(net, self.tape.base)
        self.old = online.Boundary(tuple(v.clone() for v in first.world), *(v.clone() for v in first[1:]))
        self.graph = None
        if graph:
            # Accumulate into the same gradient addresses in every layout.
            for p in net.parameters():
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.backward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.backward()

    def backward(self):
        env, entry, draws = enter(self.net, self.tape, self.index, self.old)
        saved = []
        loss, stats, _, _ = online.trajectory(
            self.net, env, self.cfg, price=self.tape.price, draws=draws, entry=entry, record=saved.append
        )
        # The local clamps scale with the number of steps in one chunk.
        # Average after backward to leave those thresholds unchanged.
        loss.backward()
        with torch.no_grad():
            for dest, src in zip(values(self.old), values(saved[0]), strict=True):
                dest.copy_(src)
            self.total.add_(stats)
            self.index.add_(1)

    def __call__(self, update):
        self.tape.copy_(sample(self.cfg, self.case, update))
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
