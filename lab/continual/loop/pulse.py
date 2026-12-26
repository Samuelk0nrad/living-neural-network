"""Contrast command interventions in simulated bodies using the very same recurrent cell.

The extra axis in Packed is an experiment axis only. Each row has its own weights.
All rows see the same exogenous draws. Only actual packets advance a body's memory.
"""

import math
from copy import copy
from dataclasses import dataclass

import torch
from torch import nn

from .cell import OUTPUTS, Loop
from .link_world import LinkWorld
from .mechanics import Mechanism
from .practice import Practice
from .rigs import Rig


class Packed(Loop):
    """Same model as Loop, using one batched matrix multiply for many small experiments."""

    def __init__(self, models):
        nn.Module.__init__(self)
        if not models or any(type(m) is not Loop for m in models):
            raise ValueError("A nonempty group of ordinary Loop networks is required")
        keys = {(m.width, m.attention, m.change, m.time_feature) for m in models}
        if len(keys) != 1:
            raise ValueError("Only pack equally shaped networks")
        self.width, self.attention, self.change, self.time_feature = keys.pop()
        self.groups = len(models)
        for key in ("mix", "read"):
            layers = [getattr(m, key) for m in models]
            for part in ("weight", "bias"):
                self.register_parameter(f"{key}_{part}", nn.Parameter(torch.stack([getattr(m, part) for m in layers])))

    @torch.no_grad()
    def unpack(self, i):
        if not 0 <= i < self.groups:
            raise IndexError(i)
        # Reconstruct the public format without advancing the training generator.
        with torch.device("meta"):
            net = Loop(self.width, attention=self.attention, change=self.change, time_feature=self.time_feature)
        net.load_state_dict(
            {k.replace("_", "."): v[i].detach().cpu().clone() for k, v in self.named_parameters()}, assign=True
        )
        return net

    def _project(self, x, weight, bias=None):
        if x.shape[0] % self.groups:
            raise ValueError("Each network needs the same number of examples")
        part = x.reshape(self.groups, -1, x.shape[-1])
        out = torch.bmm(part, weight.transpose(1, 2))
        if bias is not None:
            out = out + bias[:, None]
        return out.reshape(*x.shape[:-1], weight.shape[1])

    def mix(self, x):
        return self._project(x, self.mix_weight, self.mix_bias)

    def read(self, x):
        weight = self.read_weight[:, :OUTPUTS] if self.attention == 2 else self.read_weight
        return self._project(x, weight, self.read_bias)

    def _attention_logits(self, h):
        return self._project(h, self.read_weight[:, -1:])

    @torch.no_grad()
    def limit(self, maximum):
        """One norm per controller. A bad gradient cannot shrink another trial's step."""
        gradients = [p.grad for p in self.parameters()]
        squares = sum(g.flatten(1).square().sum(1) for g in gradients)
        norm = squares.sqrt()
        scale = (maximum / (norm + 1e-6)).clamp(max=1)
        for g in gradients:
            g.mul_(scale.reshape(self.groups, *([1] * (g.ndim - 1))))
        return norm


@dataclass(frozen=True)
class Shape:
    family: str
    sensors: int
    motors: int

    def __post_init__(self):
        if self.family not in (
            "base",
            "hidden",
            "mechanism",
            "arm",
            "flight",
            "thrust",
            "rotor",
            "ranges",
            "station",
            "cold",
            "cold_clutter",
        ):
            raise ValueError(f"Unknown physical family {self.family!r}")
        if min(self.sensors, self.motors) < 1:
            raise ValueError("A physical body needs observations and motors")
        if self.family == "flight" and (self.sensors, self.motors) != (8, 2):
            raise ValueError("Planar coupled drives yield eight readings and two inputs")
        if self.family in ("base", "hidden") and self.sensors > 12:
            raise ValueError("The planar mixture has twelve distinct channels")
        if self.family in ("cold", "cold_clutter") and (self.sensors not in (12, 38) or self.motors != 4):
            raise ValueError("Cold launches need 12 or 38 sensors and four motors")
        if self.family in ("rotor", "ranges", "station"):
            low = 12 if self.family == "rotor" else 14
            if not (low <= self.sensors <= 38 and 4 <= self.motors <= 6):
                raise ValueError("Invalid motor or sensor count for a rotor lesson")


def generate(shape, batch, steps, device):
    a = (batch, steps, shape.sensors, shape.motors, device)
    if shape.family == "flight":
        # Rig normally samples on CPU and copies its parameters to the GPU.
        # Here all exogenous draws, including the wiring, stay inside the graph.
        with torch.device(device):
            env = Rig(batch, steps, lag=True)
            env.window()
        return env
    if shape.family == "arm":
        return LinkWorld(*a)
    if shape.family == "thrust":
        from .thrust_world import ThrustWorld

        return ThrustWorld(*a)
    if shape.family == "rotor":
        from .rotor_lesson import RotorLesson

        return RotorLesson(*a)
    if shape.family == "ranges":
        from .range_lesson import RangeLesson

        return RangeLesson(*a)
    if shape.family in ("cold", "cold_clutter"):
        from .cold_lesson import ColdLesson

        return ColdLesson(*a, clutter=shape.family == "cold_clutter")
    if shape.family == "station":
        from .station_lesson import StationLesson

        return StationLesson(*a)
    if shape.family == "mechanism":
        return Mechanism(*a, variety=8, fast=1.0)
    return Practice(*a, variety=12 if shape.family == "hidden" else 4, fast=1.0)


def copies(x, groups, axis=0):
    return torch.cat([x] * groups, axis) if groups > 1 else x


def replicate(env, groups, *, lives=None):
    """Copy the physical draws only. Keep an independent trajectory for each policy."""
    result = copy(env)
    batch = len(env.u)
    timed = {"commands", "noise", "draws", "periods", "responses", "retention", "impulse", "utility"}
    for k, v in vars(env).items():
        if isinstance(v, torch.Tensor):
            axis = int(k in timed)
            if v.ndim <= axis or v.shape[axis] != batch:
                raise ValueError(f"Unknown life axis for {k} with shape {tuple(v.shape)}")
            if lives is not None:
                v = v[:, lives] if axis else v[lives]
            setattr(result, k, copies(v, groups, axis))
    if hasattr(env, "batch"):
        result.batch = len(result.u)
    return result


def signals(commands, kind):
    """Action distributions for the observed history. No replay rule is used to act."""
    if kind == "white":
        return commands
    n, b, m = commands.shape
    if kind == "hold":
        return commands[::4].repeat_interleave(4, dim=0)[:n]
    if kind == "smooth":
        previous = torch.zeros_like(commands[0])
        trajectory = []
        for u in commands.unbind(0):
            previous = torch.lerp(previous, u, 0.30)
            trajectory.append(previous)
        return torch.stack(trajectory)
    if kind not in ("balanced", "mixed", "renew"):
        raise ValueError("Unknown exploration distribution")
    # Randomly signed and permuted non-constant Walsh columns. Within one
    # period all channels have zero mean and their dot products vanish.
    period = 1 << m.bit_length()
    if kind == "renew":
        # Match the repeating control through the first period. Redraw
        # subsequent patterns independently while keeping each life's gain.
        first = signals(commands[:period], "balanced")
        if n <= period:
            return first
        scale = first[0, :, :1].abs()
        blocks = [first]
        for start in range(period, n, period):
            fresh = signals(commands[start : start + period], "balanced")
            blocks.append(fresh.sign() * scale)
        return torch.cat(blocks)
    times = torch.arange(n, device=commands.device)[:, None, None] % period
    order = torch.rand(b, period - 1, device=commands.device).argsort(1)[:, :m] + 1
    phase = torch.randint(period, (b, 1), device=commands.device)
    bits = ((times + phase) % period) & order
    mask = torch.zeros_like(bits)
    for i in range(m.bit_length()):
        mask = mask ^ ((bits >> i) & 1)
    polarity = torch.where(torch.rand((b, m), device=commands.device) < 0.5, 1.0, -1.0)
    scale = 0.35 + 0.55 * torch.rand(b, 1, device=commands.device)
    x = (1 - 2 * mask) * polarity * scale
    if kind == "mixed":
        x = torch.where(torch.rand(b, 1, device=commands.device) < 0.5, commands, x)
    return x


@dataclass(frozen=True)
class Lesson:
    """One intervention on how the network is trained. No switches in the live controller."""

    name: str
    scale: float = 1.0
    twin: float = 0.0
    effect: float = 0.0
    relative: float = 0.0
    feedback: float = 1.0
    couple: bool = False
    exchange: bool = False
    power: float = 0.0
    smooth: float = 0.0
    late: float = 0.0
    # Improve the same controller on ambient observations under its own actions.
    refresh: float = 0.0
    # Compress large changes in the loss only. The prediction stays in its original units.
    compress: float = 0.0
    # A probe for distinguishing what is in memory from what prediction training adds to it.
    read_only: bool = False
    # Closed-loop practice only. Penalize the squared displacement of the whole observation.
    packet: float = 0.0
    # Goal practice only. Scale an unrelated terminal memory for one start in four.
    wrong_history: float = 0.0
    # Goal practice only. Upper fraction of a life spent observing random commands.
    prefix: float = 0.0
    # Goal practice only. Multiply centered command gradients by 1+d and divide their mean by it.
    differential: float = 0.0
    # Supervise the same motor outputs with local optima on the current controller's visits.
    teacher: float = 0.0
    # Fraction of the schedule to fade coaching over. Zero keeps a constant weight.
    fade_teacher: float = 0.0
    rotate_teacher: bool = False
    center_teacher: bool = False
    # Temporary excitation of the delivered training commands, faded during practice.
    jitter: float = 0.0
    # Training only. Match the frozen incoming policy in the original motor coordinates.
    imitate: float = 0.0
    recovery: float = 0.0
    # Training only. Replay an entire recorded visit, with no source flag in the policy.
    replay: float = 0.0
    replay_source: str = "better"
    # Optional weighting of the training reward, without adding any policy inputs.
    priority: str = ""
    # Training labels can identify when to add credit, never how to respond.
    event_credit: str = ""
    # Optional sensor-only pretraining on four simultaneous motor interventions.
    corners: bool = False
    balanced: bool = False
    interaction: float = 1.0

    def __post_init__(self):
        if not self.name or not self.name.replace("_", "").isalnum():
            raise ValueError("Provide a short experiment name")
        if not all(0 <= v <= 1 for v in (self.twin, self.relative, self.late, self.wrong_history, self.prefix)):
            raise ValueError("Mixture weights must be in [0,1]")
        if any(type(x) is not bool for x in (self.rotate_teacher, self.center_teacher)):
            raise ValueError("Teacher controls must be boolean")
        if (self.rotate_teacher or self.center_teacher) and not self.teacher:
            raise ValueError("Teacher controls require a positive teaching weight")
        if self.fade_teacher > 1 or self.fade_teacher and not self.teacher:
            raise ValueError("A teaching taper requires labels and a fraction in (0,1]")
        if self.jitter > 1:
            raise ValueError("Command jitter must be in [0,1]")
        if any(type(x) not in (float, int) for x in (self.imitate, self.recovery)):
            raise ValueError("Command imitation weights must be numbers")
        if type(self.replay) not in (int, float) or self.replay_source not in (
            "better",
            "recent",
            "older",
            "either",
            "shifted",
            "pooled",
        ):
            raise ValueError("Invalid history replay setting")
        if type(self.corners) is not bool or type(self.balanced) is not bool:
            raise ValueError("Choose boolean four-command controls")
        if type(self.interaction) not in (int, float) or (
            not self.corners and (self.balanced or self.interaction != 1)
        ):
            raise ValueError("Mixed effects require four commands")
        if self.corners and (self.exchange or self.twin or self.feedback or self.compress or self.read_only):
            raise ValueError("Four-command pretraining uses raw sensor targets and all four branches")
        if self.event_credit not in ("", "early", "later", "uniform"):
            raise ValueError("Unknown event credit window")
        if self.priority not in ("", "delay", "shifted_delay", "difficulty", "shifted_difficulty"):
            raise ValueError("Unknown training priority")
        if not isinstance(self.read_only, bool) or self.read_only and self.refresh <= 0:
            raise ValueError("The readout control requires an auxiliary learning signal")
        if self.compress and not self.effect:
            raise ValueError("Compression applies only to differences between commands")
        if any(
            not math.isfinite(v) or v < 0
            for k, v in vars(self).items()
            if k not in ("name", "replay_source", "priority", "event_credit")
        ):
            raise ValueError("Weights must be finite and nonnegative")


LESSONS = (
    Lesson("cold", scale=0),
    Lesson("single"),
    Lesson("matched", twin=0.5),
    Lesson("effect", twin=0.5, effect=1),
    Lesson("relative", twin=0.5, effect=1, relative=1),
    Lesson("shuffled", twin=0.5, effect=1, relative=1, exchange=True),
    Lesson("together", twin=0.5, effect=1, relative=1, couple=True),
    Lesson("sensory", twin=0.5, effect=1, relative=1, feedback=0),
)


def grouped(x, groups):
    return x.reshape(groups, -1).mean(1)


def shared_queries(net, state, x, reward, noise, price, a, b, joint, *, read_only=None, held_ticks=1):
    """Two private calls have the same past. Their states never reach the actuator."""
    if type(held_ticks) is not int or held_ticks < 1:
        raise ValueError("A private hold requires a positive integer number of ticks")
    if held_ticks != 1 and net.time_feature:
        raise ValueError("Nonzero private codes would change the zero-time marker")
    g = net.groups

    def pair(u, v):
        return torch.cat((u.unflatten(0, (g, -1)), v.unflatten(0, (g, -1))), 1).flatten(0, 1)

    p, q = pair(x, x), pair(reward, reward)
    packet = (
        p,
        torch.zeros_like(p),
        q,
        torch.zeros_like(q),
        pair(a, b),
        pair(noise, noise),
        # Real elapsed time is positive. Preserve zero for the ordinary private call.
        torch.zeros_like(q) if held_ticks == 1 else torch.full_like(q, -0.25 * math.log2(held_ticks)),
        pair(price, price),
    )
    temp, y = net(pair(state, state), *packet)
    if joint is not None:
        again, z = net(temp, *packet)
        y = torch.where(joint[:, None, None, None], z, y)
        if read_only is not None:
            temp = torch.where(joint[:, None, None, None], again, temp)
    if read_only is not None:
        # Only forecast rows receive this gradient. The ordinary motor path is untouched.
        y = torch.where(read_only[:, None, None, None], net.read(temp.detach()), y)
    y = y.reshape(g, 2, -1, *y.shape[1:])

    def extract(v):
        v = v.flatten(0, 1)
        return v[..., 1].mean(2), v[..., 2].mean((1, 2))[:, None], v[..., 3].mean((1, 2))[:, None]

    return extract(y[:, 0]), extract(y[:, 1])


def consequence(env, state, command, t, horizon):
    """A fixed test pulse. Every branch starts with its actual queued motor command."""
    with torch.no_grad():
        for k in range(t, t + horizon):
            state, reward = env.step(state, command, k)
        return env.observe(state, t + horizon), reward


def single_error(predicted, measured, x, reward, feedback, g):
    a, b, c = predicted
    dx, dr = 5 * (measured[0] - x), 5 * (measured[1] - reward)
    surprise = torch.nn.functional.softplus(c) - (b - dr).detach().abs()
    return grouped((a - dx).square(), g) + feedback * grouped((b - dr).square() + 0.3 * surprise.square(), g)


def signed_error(a, b, left, right, exchange, relative, g, compress=None):
    """Remove common motion. Normalize over paired lives, never using a future input."""
    observed = (5 * (left - right)).unflatten(0, (g, -1))
    # The shuffled control preserves the response scale and histogram in each fit.
    target = torch.where(exchange[:, None, None], observed.roll(1, 1), observed).flatten(0, 1)
    estimate = a - b
    if compress is not None:
        # Use the same monotone map on both sides, with no division by the measured effect.
        # Zero is the original loss, including in the controls packed next to an intervention.
        def transformed(t):
            return torch.where(compress > 0, (t * compress).asinh() * 0.125, t)

        estimate, target = transformed(estimate), transformed(target)
    error = grouped((estimate - target).square(), g)
    energy = grouped(target.square(), g)
    # A finite floor limits how much a tiny or fully queued response can matter.
    weight = torch.lerp(torch.ones_like(energy), 0.10 / (0.01 + energy), relative.to(energy))
    return error * weight


class LessonBatch:
    def __init__(self, lessons, batch, device):
        if not lessons or batch < 2:
            raise ValueError("Expected distinct lives")
        self.g = len(lessons)
        self.batch = batch
        self.joint = self.effect = None
        self.rehearse = any(x.refresh for x in lessons)
        self.four = any(x.corners for x in lessons)
        if self.four and not all(x.corners for x in lessons):
            raise ValueError("Use the same number of physical branches in all packed fits")
        self.priority = tuple(x.priority for x in lessons) if any(x.priority for x in lessons) else ()
        self.credit = None
        if any(x.event_credit for x in lessons):
            from .credit_window import CreditWindow

            self.credit = CreditWindow(lessons, batch, device, modes=tuple(x.event_credit or "plain" for x in lessons))
        self.copy_commands = any(x.imitate or x.recovery for x in lessons)
        for key in vars(lessons[0]):
            if key not in ("name", "replay_source", "replay", "priority", "event_credit"):
                values = [getattr(x, key) for x in lessons]
                if key in ("packet", "wrong_history", "prefix", "differential", "teacher", "jitter") and not any(
                    values
                ):
                    setattr(self, key, None)
                    continue
                dtype = (
                    torch.bool
                    if key
                    in ("exchange", "couple", "read_only", "rotate_teacher", "center_teacher", "corners", "balanced")
                    else torch.float32
                )
                setattr(self, key, torch.tensor(values, device=device, dtype=dtype))
        self.detached = self.read_only.repeat_interleave(2 * batch) if any(x.read_only for x in lessons) else None
        self.curve = self.compress.repeat_interleave(batch)[:, None] if any(x.compress for x in lessons) else None
        if any(item.couple for item in lessons):
            self.joint = self.couple.repeat_interleave(2 * batch)
        self.active = self.scale > 0

    def check(self, net, source):
        if net.groups != self.g or len(source.u) != self.batch:
            raise ValueError("The number of packed models and lives must match the lesson batch")

    def terms(self, pred, targets, x, reward):
        left, right = targets
        a, b = pred
        g = self.g
        first = single_error(a, left, x, reward, self.feedback, g)
        second = single_error(b, right, x, reward, self.feedback, g)
        motion = signed_error(a[0], b[0], left[0], right[0], self.exchange, self.relative, g, self.curve)
        gain = signed_error(a[1], b[1], left[1], right[1], self.exchange, self.relative, g, self.curve)
        both = torch.lerp(first, second, self.twin.to(first))
        return both + self.effect * (motion + self.feedback * gain), first, motion, gain


def _hold_limit(held_ticks, horizon):
    if not isinstance(held_ticks, tuple) or any(type(k) is not int or k < 1 for k in held_ticks):
        raise ValueError("Use a tuple of positive integer hold durations")
    if held_ticks and (horizon != 1 or tuple(sorted(set(held_ticks))) != held_ticks):
        raise ValueError("Choose either a fixed horizon or increasing private hold durations")
    return held_ticks[-1] if held_ticks else horizon


def _held_terms(net, spec, memory, inputs, env, world, t, a, b, ticks, *, repeats=1, read_only=None):
    """Same history and alternatives at every duration. Equal weight per duration."""
    x, reward = inputs[:2]
    pair = copies(a, repeats), copies(b, repeats)
    queries = [
        shared_queries(net, memory, *inputs, *pair, spec.joint, read_only=read_only, held_ticks=k) for k in ticks
    ]

    @torch.no_grad()
    def outcomes(command):
        state = world
        labels = []
        for k in range(1, ticks[-1] + 1):
            state, result = env.step(state, command, t + k - 1)
            if k in ticks:
                labels.append((copies(env.observe(state, t + k), repeats), copies(result, repeats)))
        return labels

    terms = [
        torch.stack(spec.terms(pred, (left, right), x, reward), 1)
        for pred, left, right in zip(queries, outcomes(a), outcomes(b), strict=True)
    ]
    return torch.stack(terms).mean(0)


def _corner_terms(net, spec, memory, inputs, env, world, t, corners, ticks):
    """Treat the four queries as private. Only the original command advances the life."""
    from .motor_forks import terms

    x = inputs[0]
    commands = tuple(copies(u, spec.g) for u in corners)

    @torch.no_grad()
    def outcomes(command):
        state = world
        labels = []
        for k in range(1, ticks[-1] + 1):
            state, _ = env.step(state, command, t + k - 1)
            if k in ticks:
                labels.append(copies(env.observe(state, t + k), spec.g))
        return labels

    logs = []
    for k, labels in zip(ticks, zip(*(outcomes(u) for u in corners), strict=True), strict=True):
        pred = tuple(
            answer[0]
            for a, b in (commands[:2], commands[2:])
            for answer in shared_queries(net, memory, *inputs, a, b, spec.joint, held_ticks=k)
        )
        value = terms(
            pred,
            labels,
            x,
            mixed=spec.interaction,
            null=spec.balanced,
            relative=spec.relative,
            effect=spec.effect,
            pulse_relative=spec.relative,
        )
        logs.append(torch.stack(value, 1))
    return torch.stack(logs).mean(0)


def pretrain(net, source, spec, *, steps, horizon=1, stride=4, pattern="white", twins=False, held_ticks=()):
    """Read an open-loop life. Compare private commands from identical physical states."""
    spec.check(net, source)
    limit = _hold_limit(held_ticks, horizon)
    if steps < stride or stride < 1 or horizon < 1 or steps + limit - 1 > len(source.commands):
        raise ValueError("A full history and space for every query are required")
    g = spec.g
    actions = signals(source.commands, pattern)
    # Either one wire changes alone, or all change together. Keep the same past and noise.
    random_one = torch.rand_like(actions).argmax(-1, keepdim=True)
    mask = torch.arange(actions.shape[-1], device=actions.device) == random_one
    choice = torch.rand_like(actions[..., :1])
    if spec.four:
        from .motor_forks import commands

        if not held_ticks or actions.shape[-1] < 2:
            raise ValueError("Four commands require timed queries and at least two motors")
        # Reuse the two ordinary intervention draws. Skip the selected motor
        # when ranking the remaining ports. Even a twin has exactly this tape.
        other = (choice * (actions.shape[-1] - 1)).long()
        pairs = torch.cat((random_one, other + (other >= random_one)), -1)
    else:
        alternate = torch.where(mask | (choice < 0.5), -actions, actions)
    if twins:
        # Keep history and interventions paired even when the exploration pattern
        # draws its own random phases, amplitudes or choice of changed wire.
        if spec.batch % 2:
            raise ValueError("A paired history requires two equal halves")
        actions = copies(actions[:, : spec.batch // 2], 2, axis=1)
        if not spec.four:
            alternate = copies(alternate[:, : spec.batch // 2], 2, axis=1)
    world = source.start()
    x = source.observe(world)
    reward = torch.zeros_like(source.elapsed)
    last_x, last_r, u = x, reward, source.u
    h = net.start(copies(x, g), copies(u, g))
    price = torch.full_like(reward, 0.25)
    half = torch.full_like(price, 0.5)
    logs = []
    for t in range(steps):
        noise = source.noise[t - t % 2]
        packet = tuple(
            copies(v, g)
            for v in (x, x - last_x, reward, reward - last_r, u, noise, half if t else source.elapsed, price)
        )
        h, _ = net(h, *packet)
        u = actions[t]
        if (t + 1) % stride == 0:
            inputs = packet[0], packet[2], packet[5], packet[-1]
            if spec.four:
                corners = commands(u, pair=pairs[t], twins=twins)
                logs.append(_corner_terms(net, spec, h, inputs, source, world, t, corners, held_ticks))
            elif held_ticks:
                logs.append(_held_terms(net, spec, h, inputs, source, world, t, u, alternate[t], held_ticks, repeats=g))
            else:
                b = alternate[t]
                pred = shared_queries(net, h, *inputs, copies(u, g), copies(b, g), spec.joint)
                targets = tuple(
                    tuple(copies(v, g) for v in consequence(source, world, branch, t, horizon)) for branch in (u, b)
                )
                logs.append(torch.stack(spec.terms(pred, targets, packet[0], packet[2]), 1))
        last_x, last_r = x, reward
        world, next_r = source.step(world, u, t)
        x, reward = source.observe(world, t + 1), source.feedback(next_r, t + 1)
    metrics = torch.stack(logs).mean(0)
    # A "cold" network receives exactly zero gradient. SGD/AdamW decay is also disabled for it.
    return (metrics[:, 0] * spec.scale).sum(), metrics.detach()


@torch.no_grad()
def _donor_memory(net, packed, spec, steps, prefix=None):
    """Replay only the second life of each quartet, in its own fit, with no new draws."""
    if spec.batch % 4:
        raise ValueError("Wrong history requires complete groups of four lives per fit")
    env = replicate(packed, 1, lives=slice(1, None, 4))
    world = env.start()
    x, u = env.observe(world), env.u
    r = torch.zeros_like(env.elapsed)
    last_x, last_r, h = x, r, net.start(x, u)
    fee, half = torch.full_like(r, 0.25), torch.full_like(r, 0.5)
    magnitude = None if spec.jitter is None else spec.jitter.repeat_interleave(spec.batch // 4)[:, None]
    for t in range(steps):
        h, out = net(h, x, x - last_x, r, r - last_r, u, env.noise[t - t % 2], half if t else env.elapsed, fee)
        if t + 1 < steps:
            last_x, last_r, u = x, r, net.motor(out)
            u = _noisy_command(u, env, t, magnitude)
            if prefix is not None:
                u = torch.where(t < prefix[1::4], env.commands[t], u)
            world, score = env.step(world, u, t)
            x, r = env.observe(world, t + 1), env.feedback(score, t + 1)
    strength = spec.wrong_history.repeat_interleave(spec.batch // 4)[:, None, None, None]
    return torch.where(strength > 0, h * strength, 0.0)


def _packet_change(packets, active, groups):
    """Mean squared Euclidean displacement per valid transition in each packed group."""
    delta = torch.stack(packets).diff(dim=0)
    if active:
        live = torch.stack(active)
        valid = live[:-1] & live[1:]
        delta = torch.where(valid[..., None], delta, 0.0)
    cost = delta.square().sum(-1).unflatten(1, (groups, -1))
    if not active:
        return cost.mean((0, 2))
    count = valid.unflatten(1, (groups, -1)).sum((0, 2))
    return cost.sum((0, 2)) / count.clamp_min(1)


def _noisy_command(u, env, t, magnitude):
    """Use only the training tape. Replay the command that actually reached the queue."""
    if magnitude is None:
        return u
    perturbed = (u + magnitude * env.commands[t - t % 2]).clamp(-1, 1)
    return torch.where(magnitude > 0, perturbed, u)


def _teach_commands(env, queries, spec, horizon, iterations=1):
    """Imitate successful local actions at visited states, with no path through the label."""
    from .teacher import target

    # A stationary simulator has all time dependence in its explicit state.
    # Joining the query times avoids capturing many copies of a simulator graph.
    rebase = getattr(env, "query_batch", None)
    if getattr(env, "stationary_steps", False) or rebase is not None:
        batch = replicate(env, len(queries)) if rebase is None else rebase([q[0] for q in queries])
        starts = tuple(torch.cat(parts) for parts in zip(*(q[1] for q in queries), strict=True))
        labels = target(batch, starts, 0, horizon=horizon, iterations=iterations).view(len(queries), *env.u.shape)
    else:
        labels = torch.stack([target(env, w, t, horizon=horizon, iterations=iterations) for t, w, _ in queries])

    predictions = torch.stack([p for _, _, p in queries])
    # Rolling within a life keeps the command distribution identical. It breaks
    # which actuator should get each label, never mixing lives or packed fits.
    swap = spec.rotate_teacher.repeat_interleave(spec.batch)[None, :, None]
    labels = torch.where(swap, labels.roll(1, dims=-1), labels)
    error = predictions - labels
    centered = spec.center_teacher.repeat_interleave(spec.batch)[None, :, None]
    error = torch.where(centered, error - error.mean(-1, keepdim=True), error)
    losses = error.square().mean(-1)
    active = getattr(env, "packet_active", None)
    if active is None:
        return losses.reshape(len(queries), spec.g, spec.batch).mean((0, 2))
    valid = torch.stack([active(w) for _, w, _ in queries]).reshape_as(losses)
    count = valid.reshape(len(queries), spec.g, spec.batch).sum((0, 2))
    total = torch.where(valid, losses, 0).reshape(len(queries), spec.g, spec.batch).sum((0, 2))
    return total / count.clamp_min(1)


@torch.no_grad()
def _priorities(source, values, kinds):
    """Mean-one weights per model. The shifted control preserves their distribution.

    The physical-delay variant is a label available to the simulator during
    training. The difficulty variant needs only the observed reward. Neither
    changes which trajectories the controller observes on this forward pass.
    """
    _, groups, batch = values.shape
    if len(kinds) != groups:
        raise ValueError("Expected one priority per lesson")
    delay = getattr(source, "lag", getattr(source, "delay", None))
    ones = values.new_ones(batch)
    if delay is None:
        # A world with no delay information stays equally weighted.
        tilt = ones
    else:
        raw = delay.to(values).reshape(batch, -1)
        tilt = 1 + 2 * raw.mean(1) / raw.amax().clamp_min(1e-8)
    means = values.mean(0)
    hi, lo = means.amax(1, keepdim=True), means.amin(1, keepdim=True)
    hard = 1 + 2 * (hi - means) / (hi - lo).clamp_min(1e-8)
    weights = []
    for i, kind in enumerate(kinds):
        row = {"": ones, "delay": tilt, "difficulty": hard[i]}[kind.removeprefix("shifted_")]
        if kind.startswith("shifted_"):
            row = row.roll(1)
        weights.append(row / row.mean())
    return torch.stack(weights)


def control(
    net,
    source,
    spec,
    *,
    steps,
    bound=4.0,
    refresh_horizon=1,
    held_ticks=(),
    teacher_horizon=16,
    teacher_stride=8,
    teacher_iterations=1,
    visit=None,
    reference=None,
):
    """Fixed-rate goal practice with the same anonymous packets as the 40 ms controller."""
    spec.check(net, source)
    longest = _hold_limit(held_ticks, refresh_horizon)
    if type(refresh_horizon) is not int or refresh_horizon < 1 or steps + longest - 1 > len(source.commands):
        raise ValueError("The training tape must cover the last held-command question")
    if visit is not None and spec.rehearse and longest + 3 > steps:
        raise ValueError("Continued practice must finish a full refresh before its optimizer step")
    if held_ticks and (not spec.rehearse or steps < 4):
        raise ValueError("Private holds require active refresh and at least four steps")
    g = spec.g
    env = replicate(source, g)
    world = env.start()
    x = env.observe(world)
    r = torch.zeros_like(env.elapsed)
    last_x, last_r, u = x, r, env.u
    h = net.start(x, u)
    first_elapsed = env.elapsed
    # A reset changes the history and its first time interval. Both cases
    # share the same horizon cutoff at optimizer boundaries.
    continuing = visit is not None and not visit.restart
    if continuing:
        if spec.wrong_history is not None:
            raise ValueError("An unrelated starting memory would interrupt a continuous visit")
        world, x, r, last_x, last_r, u, h = visit.begin(world, x, r, last_x, last_r, u, h)
        first_elapsed = torch.where(visit.age == 0, env.elapsed, 0.5)
    prefix = None
    if spec.prefix is not None and steps > 1:
        # Odd noise rows never enter packets. A sum modulo one gives a uniform
        # draw per life, shared by twins and fits, without selecting a motor.
        draw = ((env.noise[1] + 1) * 0.5).sum(-1, keepdim=True).frac()
        prefix = (draw * steps * spec.prefix.repeat_interleave(spec.batch)[:, None]).floor()
        if continuing:
            prefix = torch.where(visit.age == 0, prefix, 0.0)
    if spec.wrong_history is not None:
        h[::4] = _donor_memory(net, env, spec, steps, prefix)
    fee = torch.full_like(r, 0.25)
    half = torch.full_like(r, 0.5)
    outcomes, movement, roughness, auxiliary = [], [], [], []
    if spec.packet is not None:
        # A world can flag discontinuities for the loss. No flag enters the recurrent cell.
        is_active = getattr(env, "packet_active", None)
        packets, active = [x], [is_active(world)] if is_active else []
    limit = bound / (steps * spec.batch)
    per_life = [] if spec.priority else None
    caps = None

    def bounded(grad):
        # The loss weights are known only after rolling out the full window.
        # Scale the local clipping limit as well as the loss, preserving the
        # clipping decision each life would have made without reweighting.
        if caps is None:
            return grad.clamp(-limit, limit)
        maximum = caps.reshape(-1, *([1] * (grad.ndim - 1)))
        return grad.clamp(-maximum, maximum)

    gain = None
    if spec.differential is not None and u.shape[-1] > 1 and torch.is_grad_enabled():
        gain = (1 + spec.differential).repeat_interleave(spec.batch)[:, None]

    def rebalance(grad):
        # Reduce over motors only. Pass inactive lanes through without rounding.
        common = grad.mean(-1, keepdim=True)
        scale = gain.to(grad)
        return torch.where(scale > 1, common / scale + (grad - common) * scale, grad)

    credit = spec.credit
    weights = credit.weights(env, steps) if credit is not None and net.training and torch.is_grad_enabled() else None
    memory = h
    if spec.copy_commands != (reference is not None):
        raise ValueError("Self-imitation requires a frozen reference and matching lesson weights")
    if reference is not None:
        mentor = reference.begin(x, u, visit)
        imitation = []
    queries = []
    magnitude = None if spec.jitter is None else spec.jitter.repeat_interleave(spec.batch)[:, None]
    if spec.teacher is not None and (
        any(type(x) is not int or x < 1 for x in (teacher_stride, teacher_horizon, teacher_iterations))
        or teacher_stride + teacher_horizon - 1 > steps
    ):
        raise ValueError("Reserve at least one full command teaching interval")
    for t in range(steps):
        noise = env.noise[t - t % 2]
        packet = x, x - last_x, r, r - last_r, u, noise, half if t else first_elapsed, fee
        h, out = net(h, *packet)
        command = _noisy_command(net.motor(out), env, t, magnitude)
        if prefix is not None:
            forced = t < prefix
            command = torch.where(forced, env.commands[t], command)
        if weights is not None:
            # One detached packet replay carries credit only through the shared
            # parameters and recurrent state, never through an earlier actuator.
            memory, command = credit.replay(net, memory, packet, command, weights[t])
        if gain is not None:
            command.register_hook(rebalance)  # Before the usual componentwise bound.
        if bound > 0 and torch.is_grad_enabled():
            h.register_hook(bounded)
            command.register_hook(bounded)
        movement.append(grouped(command.square(), g))
        roughness.append(grouped((command - u).square(), g))
        nxt, result = env.step(world, command, t)
        observation = env.observe(nxt, t + 1)
        if spec.packet is not None:
            packets.append(observation)
            if is_active:
                active.append(is_active(nxt))
        if spec.rehearse or spec.teacher is not None or reference is not None:
            # A second pass sees exactly the realized history. No auxiliary loss
            # can improve by steering the physical world toward easier examples.
            detached = tuple(v.detach() for v in packet)
            memory, votes = net(memory, *detached)
            if reference is not None:
                mentor, goal = reference.command(env, mentor, detached, t)
                active = getattr(env, "packet_active", None)
                imitation.append(
                    reference.loss(env, net.motor(votes), goal, spec, t, active(world) if active else None)
                )
            if spec.teacher is not None and (t + 1) % teacher_stride == 0 and t + teacher_horizon <= steps:
                queries.append((t, tuple(s.detach() for s in world), net.motor(votes)))
            # A continued life must not use a switch from the next window as
            # supervision before the optimizer changes the controller.
            if spec.rehearse and (t + 1) % 4 == 0 and (visit is None or t + longest <= steps):
                a, b = command.detach(), env.commands[t]
                if prefix is not None:
                    # The normal alternative is already executing on forced ticks.
                    b = torch.where(forced, -b, b)
                inputs = detached[0], detached[2], noise, fee
                if held_ticks:
                    terms = _held_terms(
                        net, spec, memory, inputs, env, world, t, a, b, held_ticks, read_only=spec.detached
                    )
                    auxiliary.append(terms[:, 0])
                else:
                    pred = shared_queries(net, memory, *inputs, a, b, spec.joint, read_only=spec.detached)
                    # Only one command enters the live trajectory. Both held-command
                    # labels come from the same pre-action state and cannot backpropagate.
                    left = (
                        (observation.detach(), result.detach())
                        if refresh_horizon == 1
                        else consequence(env, world, a, t, refresh_horizon)
                    )
                    truth = left, consequence(env, world, b, t, refresh_horizon)
                    auxiliary.append(spec.terms(pred, truth, detached[0], detached[2])[0])
        last_x, last_r, u = x, r, command
        x, r, world = observation, env.feedback(result, t + 1), nxt
        outcomes.append(grouped(result, g))
        if per_life is not None:
            per_life.append(result.reshape(g, spec.batch))
    if visit is not None:
        visit.finish(world, x, r, last_x, last_r, u, h)
    returns = torch.stack(outcomes)
    mean, late = returns.mean(0), returns[steps // 2 :].mean(0)
    power, variation = torch.stack(movement).mean(0), torch.stack(roughness).mean(0)
    # Keep logged returns unweighted so all rows can be compared on the same scale.
    objective, tail = mean, late
    if per_life is not None:
        values = torch.stack(per_life)
        weight = _priorities(source, values, spec.priority)
        caps = weight * limit
        selected = (values * weight).mean(-1)
        objective, tail = selected.mean(0), selected[steps // 2 :].mean(0)
    loss = -torch.lerp(objective, tail, spec.late.to(mean)) + spec.power * power + spec.smooth * variation
    if auxiliary:
        loss = loss + spec.refresh * torch.stack(auxiliary).mean(0)
    if queries:
        loss = loss + spec.teacher * _teach_commands(env, queries, spec, teacher_horizon, teacher_iterations)
    if reference is not None:
        reference.finish(mentor)
        overall, immediate = torch.stack(imitation).mean(0).unbind(1)
        loss = loss + spec.imitate * overall + spec.recovery * immediate
    if spec.packet is not None:
        loss = loss + spec.packet * _packet_change(packets, active, g)
    return loss.sum(), torch.stack((mean, late, power, variation), 1).detach()
