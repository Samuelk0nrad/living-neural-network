"""Lets a brain live.

A life is a list of phases. Each phase is some minutes in one body, with events on the
way: a motor gets reversed, a sensor is plugged in, the rules change. The brain is
created once and never reset; all it ever gets is `attach`, `detach` and `step`.
"""

from __future__ import annotations

import time
import traceback
import zlib
from dataclasses import dataclass, field

import numpy as np

from .api import Brain, Port
from .worlds import DT, WORLDS


@dataclass(frozen=True)
class Phase:
    world: str
    minutes: float
    options: dict = field(default_factory=dict)
    events: tuple = ()  # (minute, name) pairs, counted from the start of the phase
    body: str = ""  # phases with the same body share one world: the brain returns to it


@dataclass(frozen=True)
class Life:
    name: str
    phases: tuple[Phase, ...]

    def scaled(self, factor: float) -> Life:
        """The same life with every duration multiplied by `factor` (for quick trials)."""
        phases = tuple(
            Phase(p.world, p.minutes * factor, p.options, tuple((m * factor, e) for m, e in p.events), p.body)
            for p in self.phases
        )
        return Life(self.name, phases)


@dataclass
class Segment:
    """A stretch of a life in which nothing changes from outside."""

    start: int
    stop: int
    phase: int
    label: str  # "start" or the event that opened it
    world: str
    prediction_error: float = 0.0  # squared error of the brain's predictions
    persistence_error: float = 0.0  # squared error of "nothing changes"


@dataclass
class Record:
    valence: np.ndarray
    tags: np.ndarray
    segments: list[Segment]
    faults: int = 0  # commands that were missing, misshapen or not finite
    jerk: float = 0.0  # mean squared change of a motor command from one tick to the next
    error: str = ""  # traceback if the brain crashed; the body went limp from then on
    seconds: float = 0.0
    stats: dict = field(default_factory=dict)


class Wiring:
    """The cable between one body and the brain.

    It hides what every wire means: ports get opaque names, and the elements of vector
    ports are shuffled and randomly inverted. The scrambling is fixed for a life, so a
    body the brain returns to looks the same as before.
    """

    def __init__(self, seed: int, body: str):
        self.seed, self.body = seed, body
        self.plugs: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
        self.failed: set[str] = set()
        self.faults = 0
        self.last: dict[str, np.ndarray] = {}
        self.jerk_sum, self.jerk_count = 0.0, 0

    def plug(self, port: Port):
        if port.name not in self.plugs:
            rng = np.random.default_rng([self.seed, zlib.crc32(f"{self.body}/{port.name}".encode())])
            scramble = port.modality == "vector"
            order = rng.permutation(port.size) if scramble else np.arange(port.size)
            sign = rng.choice([-1.0, 1.0], port.size) if scramble else np.ones(port.size)
            alias = f"{port.kind}-{rng.integers(16**6):06x}"
            self.plugs[port.name] = (alias, order, sign)
        return self.plugs[port.name]

    def outside(self, port: Port) -> Port:
        """The port as the brain gets to see it."""
        return Port(self.plug(port)[0], port.kind, port.size, port.modality, port.shape)

    def to_brain(self, senses):
        out = {}
        for name, value in senses.items():
            alias, order, sign = self.plugs[name]
            out[alias] = np.zeros(len(order)) if name in self.failed else value[order] * sign
        return out

    def to_body(self, commands, actuators):
        actions = {}
        for port in actuators:
            alias, order, sign = self.plugs[port.name]
            command = commands.get(alias) if isinstance(commands, dict) else None
            command = np.asarray(command, dtype=float) if command is not None else np.zeros(0)
            if command.shape != (port.size,) or not np.all(np.isfinite(command)):
                self.faults += 1
                command = np.zeros(port.size)
            command = np.clip(command, -1, 1)
            if port.name in self.last:
                self.jerk_sum += float(np.sum((command - self.last[port.name]) ** 2))
                self.jerk_count += port.size
            self.last[port.name] = command
            action = np.empty(port.size)
            action[order] = command * sign
            actions[port.name] = action
        return actions

    def event(self, name: str) -> bool:
        """Apply a cable fault; returns False if `name` is not one."""
        kind, _, port = name.partition(":")
        if port not in self.plugs or kind not in ("flip", "swap", "fail", "heal"):
            return False
        alias, order, sign = self.plugs[port]
        if kind == "flip":  # one motor now turns the other way
            sign[0] = -sign[0]
        elif kind == "swap":  # two motors exchanged
            order[[0, 1]] = order[[1, 0]]
        elif kind == "fail":  # a sensor goes silent
            self.failed.add(port)
        else:
            self.failed.discard(port)
        return True


class Wanderer:
    """Baseline: smooth random motor commands."""

    def __init__(self, seed):
        self.rng = np.random.default_rng([seed, 77])
        self.state = {}

    def act(self, actuators):
        actions = {}
        for port in actuators:
            x = self.state.get(port.name, np.zeros(port.size))
            x = x - x * DT / 0.3 + np.sqrt(2 * DT / 0.3) * 0.6 * self.rng.standard_normal(port.size)
            self.state[port.name] = x
            actions[port.name] = np.clip(x, -1, 1)
        return actions


def live(life: Life, seed: int, brain: Brain | None = None, policy: str = "brain", watch=None) -> Record:
    """Run one life and record how it felt.

    `policy` is "brain", or one of the references "expert", "random" and "still".
    `watch(tick, world, senses, actions, valence)` is called every tick if given.
    """
    steps = [round(p.minutes * 60 / DT) for p in life.phases]
    valence_log = np.zeros(sum(steps), dtype=np.float32)
    tags = np.zeros(sum(steps), dtype=np.uint8)
    segments: list[Segment] = []
    worlds: dict[str, object] = {}
    wirings: dict[str, Wiring] = {}
    attached: dict[str, Port] = {}
    wanderer = Wanderer(seed)
    error = ""
    started = time.perf_counter()
    tick = 0

    def sync(world, wiring):
        """Tell the brain which ports exist now."""
        nonlocal error
        wanted = {wiring.outside(port).name: wiring.outside(port) for port in world.ports()}
        if brain is not None and not error:
            try:
                for alias in [a for a in attached if a not in wanted]:
                    brain.detach(alias)
                for alias, port in wanted.items():
                    if alias not in attached:
                        brain.attach(port)
            except Exception:
                error = traceback.format_exc()
        attached.clear()
        attached.update(wanted)
        return [port for port in world.ports() if port.kind == "actuator"]

    for index, phase in enumerate(life.phases):
        key = phase.body or f"#{index}"
        if key not in worlds:
            worlds[key] = WORLDS[phase.world](seed=seed * 1000 + len(worlds), **phase.options)
            wirings[key] = Wiring(seed, key)
        world, wiring = worlds[key], wirings[key]
        actuators = sync(world, wiring)
        senses = world.sense()
        valence = 0.0
        previous = None
        events = sorted((round(minute * 60 / DT), name) for minute, name in phase.events)
        segments.append(Segment(tick, tick, index, "start", phase.world))

        for local in range(steps[index]):
            while events and events[0][0] <= local:
                name = events.pop(0)[1]
                if not wiring.event(name):
                    world.event(name)
                actuators = sync(world, wiring)
                senses = world.sense()
                previous = None
                segments[-1].stop = tick
                segments.append(Segment(tick, tick, index, name, phase.world))

            if policy == "brain" and not error:
                seen = wiring.to_brain(senses)
                predicted = brain.prediction
                if predicted and previous is not None:
                    for alias, value in seen.items():
                        guess = predicted.get(alias)
                        if guess is not None and alias in previous and np.shape(guess) == value.shape:
                            segments[-1].prediction_error += float(np.sum((guess - value) ** 2))
                            segments[-1].persistence_error += float(np.sum((previous[alias] - value) ** 2))
                previous = seen
                try:
                    commands = brain.step(seen, valence, DT)
                except Exception:
                    error = traceback.format_exc()
                    commands = {}
                actions = wiring.to_body(commands, actuators)
            elif policy == "expert":
                actions = world.expert()
            elif policy == "random":
                actions = wanderer.act(actuators)
            else:  # "still", or a brain that crashed
                actions = {port.name: np.zeros(port.size) for port in actuators}

            valence = world.step(actions)
            senses = world.sense()
            valence_log[tick] = valence
            tags[tick] = world.tag()
            if watch is not None:
                watch(tick, world, senses, actions, valence)
            tick += 1
        segments[-1].stop = tick

    stats = {}
    if brain is not None and not error:
        try:
            stats = {k: float(v) for k, v in brain.stats().items()}
        except Exception:
            error = traceback.format_exc()
    faults = sum(w.faults for w in wirings.values())
    jerk = sum(w.jerk_sum for w in wirings.values()) / max(sum(w.jerk_count for w in wirings.values()), 1)
    return Record(valence_log, tags, segments, faults, jerk, error, time.perf_counter() - started, stats)
