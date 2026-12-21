"""Future returns after a single intervention, keeping all normal two-step examples intact."""

from copy import deepcopy

import numpy as np

from . import closed_loop_training as closed
from . import latency_training, rank_training
from .core import advance
from .data import SHAPES
from .goals import _score
from .worlds import FAMILIES, Batch

TICKS = 4
HORIZON = 15
STREAMS = 3
FORKS = 2


def positions(init, layout):
    """Cover every fork index once across the four families in one layout."""
    rng = np.random.default_rng([init, 2771, layout])
    indices = rng.permutation(len(rank_training.PREFIXES))
    return np.sort(indices.reshape(len(FAMILIES), FORKS), axis=1)


def collect(init, layout, slot, delays, indices):
    """Keep actual first-step states inside the ordinary collector, including queued motor input."""
    saved = {rank_training.PREFIXES[i]: [] for i in indices}

    class Recorder:
        # The normal collector deep-copies this wrapper on a fork. Both copies log
        # their first endpoints to the same closure, in proposed-then-zero order.
        def __init__(self, *args, **kwargs):
            self.body = Batch(*args, **kwargs)
            self.t = 0

        @property
        def observation(self):
            return self.body.observation

        def step(self, action):
            result = self.body.step(action)
            if self.t in saved:
                saved[self.t].append(deepcopy(self.body))
            self.t += 1
            return result

    data = rank_training.collect(
        init, layout, slot, len(delays), zero=True, ticks=TICKS, delay_ticks=delays, batch_factory=Recorder
    )
    starts = {}
    for i in indices:
        pair = saved[rank_training.PREFIXES[i]]
        if len(pair) != 2 or any(
            not np.array_equal(body.observation, data[2][:, i, 2 * branch]) for branch, body in enumerate(pair)
        ):
            raise ValueError("The captured states disagree with the original first outcomes")
        starts[i] = pair
    return data, starts


def menus(init, layout, slot, index, stream, count):
    """Share each future menu across both branches and its first raw draw with the random control."""
    motors = SHAPES[layout][1]
    rng = np.random.default_rng([init, 2772, layout, slot, index, stream])
    for step in range(1, HORIZON):
        # Same parity as command_interval.proposals(..., 4, "budget") on the main path.
        pairs = (5 * TICKS - 1 + (rank_training.PREFIXES[index] + step) % 2) // 2
        samples = rng.uniform(-1, 1, (count, pairs, motors))
        scaled = samples * np.max(abs(samples), axis=-1, keepdims=True)
        choices = np.concatenate((np.zeros((count, 1, motors)), scaled, -scaled), axis=1)
        yield choices, samples[:, 0]


def rollout(net, start, packed, first, label, shift, hidden, future):
    """Evaluate one batch of identical interventions under two different continuation rules."""
    actor, control = deepcopy(start), deepcopy(start)
    motors = first.shape[1]
    split = motors + shift.shape[1]
    before = packed[:, -1, motors:split]
    readings = actor.observation - shift
    reward = _score(readings, hidden)
    delta = readings - before
    if not np.array_equal(delta, label[:, :-1]) or not np.array_equal(reward, label[:, -1]):
        raise ValueError("The first measured movement or reward changed")
    # Include the forced command once. The next decision already uses its
    # actual outcome. No state or unchosen outcome is passed to the forecaster.
    past = packed[:, :-1, :split]
    memory = packed[:, :-1, split:].copy()
    total = reward.copy()
    random_total = reward.copy()
    command = first
    for candidates, random_action in future:
        past = advance(past, command, delta)
        memory[:, :-1] = memory[:, 1:]
        memory[:, -1, :-2] = readings
        memory[:, -1, -2] = reward
        memory[:, -1, -1] = 1
        values = closed.forecasts(net, past, memory, readings, candidates).sum(axis=2)
        command = candidates[np.arange(len(first)), values.argmax(axis=1)]
        actor.step(command)
        control.step(random_action)
        after = actor.observation - shift
        delta = after - readings
        readings = after
        reward = _score(readings, hidden)
        total += reward
        random_total += _score(control.observation - shift, hidden)
    return total / HORIZON, random_total / HORIZON


def dataset(net, init, layout, episodes):
    """Return original packed labels, selected-row mask and paired (row, stream, branch) returns."""
    if net.variant != "full-slope" or net.penalty != 0.001 or net.reward_window != net.history:
        raise ValueError("Expected the frozen full-slope teacher with penalty 0.001")
    indices = positions(init, layout)
    delays = latency_training.delays(init, layout, episodes, "ends")
    blocks = [collect(init, layout, slot, d, indices[slot]) for slot, d in enumerate(np.split(delays, len(FAMILIES)))]
    paths, actions, ends = (np.concatenate(cols) for cols in zip(*(data for data, _ in blocks), strict=True))
    shift, hidden = closed.goals(init, paths, actions.shape[-1])
    base = closed.pack(paths - shift[:, None], actions, ends - shift[:, None, None], hidden, net.history)
    mask = np.zeros(len(base[0]), dtype=bool)
    returns = np.zeros((len(mask), STREAMS, 2))
    random_returns = np.zeros_like(returns)
    size = episodes // len(FAMILIES)
    for slot, (_, starts) in enumerate(blocks):
        group = slice(slot * size, (slot + 1) * size)
        for index, pair in starts.items():
            rows = np.arange(group.start, group.stop) * len(rank_training.PREFIXES) + index
            mask[rows] = True
            packed, first, labels = (x[rows] for x in base)
            for stream in range(STREAMS):
                future = list(menus(init, layout, slot, index, stream, size))
                for branch, start in enumerate(pair):
                    values = rollout(
                        net, start, packed, first[:, branch], labels[:, branch, 0], shift[group], hidden[group], future
                    )
                    returns[rows, stream, branch], random_returns[rows, stream, branch] = values
    return base, mask, returns, random_returns
