"""Probe matched commands on generated states reached by frozen controllers and offline replays."""

from copy import deepcopy
from dataclasses import dataclass
from itertools import islice

import numpy as np

from .. import command_interval, proposal_sampling
from ..context import ContextAgent
from ..goals import _score
from ..worlds import Batch
from . import command_audit as audit

STARTS = 2
STEPS = max(audit.PREFIXES)
TAIL = 10
DRIVERS = ("long-attention-8", "long-attention-32", "long-signed-8", "long-signed-32")
HISTORIES = ("uniform", "held4", "random", *DRIVERS, *("shuffle-" + case for case in DRIVERS))


@dataclass
class Draw:
    world: Batch
    targets: np.ndarray
    order: np.ndarray
    menus: list
    forced: dict
    shuffle: np.ndarray

    def outcomes(self, world):
        x = world.observation[:STARTS]
        return np.take_along_axis(x, self.order, axis=1), _score(x, self.targets)

    def permute(self, commands):
        return commands[self.shuffle, np.arange(STARTS)]


def draw(seed, layout, slot, delay_ms):
    """Keep the original eight-row RNG schedule, measuring only its first two independent rows."""
    if delay_ms not in audit.DELAYS:
        raise ValueError("Unexpected motor timing")
    sensors, motors = audit.SHAPES[layout]
    rng = np.random.default_rng([seed, 7062, layout, slot])
    world = Batch(
        rng,
        audit.WORLDS,
        family=audit.FAMILIES[slot],
        sensors=sensors,
        motors=motors,
        ticks=4,
        delay_ticks=np.full(audit.WORLDS, delay_ms // 20),
    )
    commands = rng.uniform(-1, 1, (STEPS, audit.WORLDS, motors))[:, :STARTS]
    rng.integers(1, min(audit.PREFIXES), audit.WORLDS)  # Skip the prior reached-target anchors.
    targets = rng.uniform(-0.55, 0.55, (audit.WORLDS, min(2, sensors)))[:STARTS]
    order = rng.random((audit.WORLDS, sensors)).argsort(axis=1)[:STARTS]
    rng = np.random.default_rng([seed, 7063, layout, slot])
    menus = []
    for i in range(STARTS):
        bank = command_interval.proposals(int(rng.integers(2**31)), motors, 4, "budget")
        menus.append([proposal_sampling.transform(m, "radius-square") for m in islice(bank, i, STEPS + TAIL + i)])
    for t in audit.PREFIXES:
        for i, menu in enumerate(audit._menus(seed, layout, slot, t)[:STARTS]):
            menus[i][t] = menu
    uniform_menu = np.empty_like(commands)
    shuffle = np.empty((STEPS, STARTS), dtype=int)
    for i in range(STARTS):
        for t, menu in enumerate(menus[i][:STEPS]):
            uniform_menu[t, i] = menu[rng.integers(len(menu))]
        for start, stop in zip((0, *audit.PREFIXES[:-1]), audit.PREFIXES, strict=True):
            shuffle[start:stop, i] = rng.permutation(np.arange(start, stop))
    forced = {"uniform": commands, "held4": commands[::4].repeat(4, axis=0), "random": uniform_menu}
    return Draw(world, targets, order, menus, forced, shuffle)


@dataclass
class Snapshot:
    world: Batch
    readings: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray


def _agents(net, world):
    agents = [ContextAgent(net, "frozen", 0) for _ in range(STARTS)]
    for agent in agents:
        agent.connect(world.sensors + 1, world.motors)
    return agents


def _observe(agents, before, commands, after):
    for i, agent in enumerate(agents):
        agent.observe(commands[i], after[i] - before[i], before=before[i])


def _step(draw, world, commands):
    padded = np.zeros((world.count, world.motors))
    padded[:STARTS] = commands
    world.step(padded)
    x, r = draw.outcomes(world)
    return np.column_stack((x, r))


def path(draw, *, net=None, commands=None):
    """Each path has its own plant and memory. Probes can only read completed prefixes."""
    if (net is None) == (commands is None):
        raise ValueError("Provide either a driver or a fixed sequence")
    world = deepcopy(draw.world)
    agents = None if net is None else _agents(net, world)
    seen = np.empty((STEPS + 1, STARTS, world.sensors + 1))
    seen[0, :, :-1], seen[0, :, -1] = draw.outcomes(world)[0], 0
    actions = np.empty((STEPS, STARTS, world.motors))
    forks = {}
    for t in range(STEPS):
        if agents is None:
            actions[t] = commands[t]
        else:
            for i, agent in enumerate(agents):
                actions[t, i] = agent.choose(seen[t, i], draw.menus[i][t], horizon=2)
        seen[t + 1] = _step(draw, world, actions[t])
        if agents is not None:
            _observe(agents, seen[t], actions[t], seen[t + 1])
        if t + 1 in audit.PREFIXES:
            forks[t + 1] = Snapshot(
                deepcopy(world), seen[: t + 2, :, :-1].copy(), actions[: t + 1].copy(), seen[1 : t + 2, :, -1].copy()
            )
    return forks


def continuation(draw, fork, chosen, net):
    """One intervention, then nine replans from its actual consequences under a common policy."""
    world = deepcopy(fork.world)
    agents = _agents(net, world)
    prefix = len(fork.actions)
    history = max(net.history, net.reward_window)
    if prefix <= history:
        raise ValueError("The continuation needs a complete prefix and a preceding observation")
    t = prefix - history
    before = np.column_stack((fork.readings[t], fork.rewards[t - 1]))
    for k in range(t, prefix):
        after = np.column_stack((fork.readings[k + 1], fork.rewards[k]))
        _observe(agents, before, fork.actions[k], after)
        before = after
    rewards = np.empty((TAIL, STARTS))
    for t in range(TAIL):
        if t == 0:
            action = chosen
        else:
            action = np.stack(
                [agent.choose(before[i], draw.menus[i][prefix + t], horizon=2) for i, agent in enumerate(agents)]
            )
        after = _step(draw, world, action)
        _observe(agents, before, action, after)
        rewards[t] = after[:, -1]
        before = after
    return rewards


def probe(draw, fork, models, *, owner=None, next_action=None):
    """Give each observer the same prefix and rank the same physically realized alternatives."""
    prefix = len(fork.actions)
    menus = [m[prefix] for m in draw.menus]
    outcomes = audit._branches(fork.world, menus + [menus[0][:1]] * (fork.world.count - STARTS))
    values = {}
    for case in DRIVERS:
        chosen = np.empty((STARTS, fork.world.motors))
        rows = []
        for i, menu in enumerate(menus):
            motion, scores = audit.predict(
                models[case], fork.readings[:, i], fork.actions[:, i], fork.rewards[:, i], menu
            )
            actual = (outcomes[i] - fork.world.observation[i])[..., draw.order[i]]
            labels = _score(outcomes[i], draw.targets[i])
            row = audit.metrics(motion, scores, actual, labels)
            j = scores.mean(1).argmax()
            row.update(first=labels[j, 0], held=labels[j].mean())
            chosen[i] = menu[j]
            rows.append(row)
        if case == owner and next_action is not None and not np.array_equal(next_action, chosen):
            raise ValueError("Restored forecast and actual command disagree")
        if owner is not None:
            rewards = continuation(draw, fork, chosen, models["original"])
            for i, row in enumerate(rows):
                if rewards[0, i] != row["first"]:
                    raise ValueError("The first outcome changed when handing control back")
                row.update(replan2=rewards[:2, i].mean(), replan10=rewards[:, i].mean())
        values[case] = rows
    return values
