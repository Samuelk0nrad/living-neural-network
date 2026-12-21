"""Hidden changes on generated worlds with a shared past and an open-loop replay."""

from copy import deepcopy
from itertools import chain, islice

import numpy as np

from .. import command_interval, proposal_sampling
from ..context import ContextAgent
from ..goals import _score
from ..worlds import FAMILIES, Batch

SENSORS, MOTORS = 5, 3
CHANGES = ("goal", "motor", "delay")
START, STOP = 128, 192  # completed 80 ms commands, upper bound excluded
POST = 160
WINDOWS = {
    "impact": (0, 1),
    "early": (1, 5),
    "next": (5, 21),
    "late": (21, 128),
    "fresh": (128, POST),
    "all": (0, POST),
}


class _World:
    """Only 'reading' reaches the agent. Physical changes act after command selection."""

    def __init__(self, seed, slot):
        rng = np.random.default_rng([seed, 7051, slot])
        self.plant = Batch(rng, 1, family=FAMILIES[slot], sensors=SENSORS, motors=MOTORS, ticks=2)
        wiring = np.random.default_rng([seed, 7052, slot])
        self.order = wiring.permutation(SENSORS)
        self.motor = int(wiring.integers(MOTORS))
        self.target = wiring.choice([-0.45, 0.45], size=2)
        self.previous = np.zeros(MOTORS)
        self.reading = np.append(self.plant.observation[0, self.order], 0.0)

    def step(self, command, change):
        applied = command.copy()
        if change == "motor":
            applied[self.motor] *= -1
        # Each half lasts 40 ms. At delay onset the last real command continues.
        self.plant.step((self.previous if change == "delay" else applied)[None])
        self.plant.step(applied[None])
        self.previous = applied
        x = self.plant.observation[0]
        reward = _score(x, -self.target if change == "goal" else self.target)
        self.reading = np.append(x[self.order], reward)
        return reward


def _menus(seed):
    # The second bank extends the 250-menu stream, without resetting the life.
    banks = (command_interval.proposals(seed, MOTORS, 4, "budget", visit=v) for v in (0, 1))
    return [
        proposal_sampling.transform(menu, "radius-square") for menu in islice(chain.from_iterable(banks), STOP + POST)
    ]


def _act(agent, world, menu, control, change=None):
    before = world.reading
    if agent is None:
        command = menu[0 if control == "zero" else 1].copy()
    else:
        command = agent.choose(before, menu, horizon=2, reward=True)
    reward = world.step(command, change)
    if agent is not None:
        # Remember the command requested, never the hidden motor transformation.
        agent.observe(command, world.reading - before, before=before)
    return command, reward


def _summary(changed, unchanged, replay):
    result = {}
    for key, (start, stop) in WINDOWS.items():
        a, b, c = (float(np.mean(x[start:stop])) for x in (changed, unchanged, replay))
        result[key] = {"changed": a, "unchanged": b, "replay": c, "gain": a - c}
    return result


def _family(net, seed, slot, control):
    menu_seed = int(np.random.default_rng([seed, 7053, slot]).integers(2**31))
    menus = _menus(menu_seed)
    starts = {
        key: int(np.random.default_rng([seed, 7054, slot, i]).integers(START, STOP)) for i, key in enumerate(CHANGES)
    }
    world = _World(seed, slot)
    agent = None
    if net is not None:
        agent = ContextAgent(net, "frozen", menu_seed)
        agent.connect(SENSORS + 1, MOTORS)

    # Snapshot before choosing at t. Reuse the entire prefix, including the
    # last reading, drive, previous command and measured agent memories.
    forks = {}
    commands = np.empty((len(menus), MOTORS))
    rewards = np.empty(len(menus))
    for t, menu in enumerate(menus):
        for key, start in starts.items():
            if t == start:
                forks[key] = deepcopy((agent, world))
        commands[t], rewards[t] = _act(agent, world, menu, control)

    for key, start in starts.items():
        branch, changed_world = forks[key]
        replay_world = deepcopy(changed_world)
        segment = slice(start, start + POST)
        actions = np.empty((POST, MOTORS))
        changed, replay = np.empty(POST), np.empty(POST)
        for t, (menu, original) in enumerate(zip(menus[segment], commands[segment], strict=True)):
            actions[t], changed[t] = _act(branch, changed_world, menu, control, key)
            replay[t] = replay_world.step(original, key)
        # A first response is possible only after receiving an affected reading.
        different = np.flatnonzero(np.any(actions != commands[segment], axis=1))
        prefix_equal = bool(np.array_equal(actions[0], commands[start]) and changed[0] == replay[0])
        if not prefix_equal:
            raise ValueError("Identical prefixes must produce the same first action and matched changed outcome")
        yield {
            "seed": seed,
            "family": FAMILIES[slot],
            "change": key,
            "onset": start,
            "motor": world.motor if key == "motor" else None,
            "prefix_equal": prefix_equal,
            "first_response": int(different[0]) if len(different) else None,
            "pre": float(rewards[start - 16 : start].mean()),
            "windows": _summary(changed, rewards[segment], replay),
        }


def suite(net, seed, *, control=None):
    """Return twelve paired records. Supply a configured frozen model or a model-free control."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    if net is None:
        if control is None:
            control = "zero"
        if control not in ("zero", "random"):
            raise ValueError("Use zero or random for the open-loop control")
    elif control is not None:
        raise ValueError("Supply either a model or a control")
    return [row for slot in range(len(FAMILIES)) for row in _family(net, int(seed), slot, control)]
