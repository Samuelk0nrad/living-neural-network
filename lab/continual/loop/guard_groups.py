"""Full-rate guard visits grouped by body, with separate physical states and random streams."""

from copy import copy
from itertools import chain

import numpy as np

from .. import (
    latency_check,
    motion_check,
    motor_switch,
    planning_check,
    practice_check,
    ring,
    timed_goals,
    timing_check,
)
from . import guards, live_files, preference
from .rhythm import Rhythm


def _visit(net, seeds, bodies, *, reverse=False, generated_step=None):
    """Keep the original per-life matrix multiplication, motor queues, noise and 40 ms receipts."""
    if generated_step is None:
        cables = [live_files.Live("r12-full", net, seed) for seed in seeds]
    driver = Rhythm(net, len(bodies[0].observation), bodies[0].motors, seeds, score_intervals=250)
    requests = np.ones(len(seeds), bool)
    feedback = np.zeros(len(seeds))
    scores = np.empty((len(seeds), 250))

    def observe():
        return np.stack([body.observation for body in bodies])

    def send(commands, flip):
        applied = -commands if flip else commands
        if generated_step is not None:
            return generated_step(applied)
        return np.array([live.move(body, u, None) for live, body, u in zip(cables, bodies, applied, strict=True)])

    for t in range(250):
        flip = reverse and t >= 125
        first = driver.start(observe(), feedback, requests=requests)
        early = send(first, flip)
        second = driver.middle(observe(), early)
        scores[:, t], feedback = driver.complete(send(second, flip))
    return scores


def _delayed(net, seeds, name, condition):
    worlds = [motion_check.body(name, seed) for seed in seeds]
    bodies = [latency_check.Onset(w) if condition == "change" else timing_check.Delay(w, 3) for w in worlds]
    scores = _visit(net, seeds, bodies)
    # Match the original within-life reduction order, including the half cycle at five seconds.
    return np.array(
        [
            [s.mean(), np.repeat(s, 4)[:250].mean(), s[125:].mean(), w.crashes]
            for s, w in zip(scores, worlds, strict=True)
        ]
    )


def _switched(net, seeds, name):
    normal, flip = [
        _visit(net, seeds, [practice_check.body(name, seed) for seed in seeds], reverse=flag) for flag in (False, True)
    ]
    if not np.array_equal(normal[:, :125], flip[:, :125]):
        raise ValueError("Motor signs changed before the scheduled switch")
    return np.array(
        [
            [f[125:150].mean(), f[125:].mean(), n[125:150].mean(), n[125:].mean()]
            for n, f in zip(normal, flip, strict=True)
        ]
    )


def _join(worlds):
    """Inverse of worlds.Batch.fork for independently seeded, single-row generated worlds."""
    first = worlds[0]
    if any((w.family, w.count, w.sensors, w.motors) != (first.family, 1, 5, 3) for w in worlds):
        raise ValueError("Expected homogeneous single-row goal worlds")
    group = copy(first)
    group.count, group.ticks = len(worlds), 1
    for key, value in vars(first).items():
        if isinstance(value, np.ndarray):
            axis = 1 if key in ("_x", "_v", "_inverse_mass") else 0
            setattr(group, key, np.concatenate([getattr(w, key) for w in worlds], axis=axis))
    if group.family == "lattice":
        group._edges = []
        for edges in zip(*(w._edges for w in worlds), strict=True):
            i, j, rest, k = zip(*edges, strict=True)
            group._edges.append((i[0], j[0], np.concatenate(rest), np.concatenate(k)))
    group._observation.setflags(write=False)
    return group


class _Receipt:
    """One row of a physics tick. Existing goal wrappers still score their own observations."""

    def __init__(self, batch, i):
        self.batch = batch
        self.row = slice(i, i + 1)

    @property
    def observation(self):
        return self.batch.observation[self.row]

    def step(self, action):
        if not np.array_equal(action, self.sent):
            raise ValueError("Generated body changed the command sent to physics")
        self.sent = None
        return self.reward


def _generated(net, seeds, bodies):
    # Initialize each world with its own seed before joining. The reversal wraps a
    # scored GeneratedBody and also exposes a direct alias to the same physics.
    inner = [b.body.body if isinstance(b, timed_goals._Reversal) else b for b in bodies]
    batch = _join([b.world for b in bodies])
    receipts = [_Receipt(batch, i) for i in range(len(bodies))]
    for outer, raw, receipt in zip(bodies, inner, receipts, strict=True):
        outer.world = raw.world = receipt

    def step(commands):
        # Match timed_goals._Held. Score both ticks but return only the second
        # reward. In particular a reported old goal can differ from the score.
        feedback = np.empty(len(bodies))
        for _ in range(2):
            physical = batch.step(commands)
            for i, (body, view) in enumerate(zip(bodies, receipts, strict=True)):
                view.sent, view.reward = commands[view.row], physical[view.row]
                feedback[i] = body.step(commands[i])
                if view.sent is not None:
                    raise ValueError("Generated body skipped a physics tick")
        return feedback

    try:
        _visit(net, seeds, bodies, generated_step=step)
    finally:
        for i, (outer, raw) in enumerate(zip(bodies, inner, strict=True)):
            outer.world = raw.world = batch.fork([i])
    return bodies


def _conditions(net, seeds, groups):
    """Run independent copies of one world family in a single batch.

    Every copy has its own physics, feedback, draws and recurrent state.
    _generated advances the supplied objects in place, in condition-major order.
    """
    if not groups or not len(seeds) or any(len(bodies) != len(seeds) for bodies in groups):
        raise ValueError("Each condition needs its own complete set of starts")
    bodies = list(chain.from_iterable(groups))
    if len(set(map(id, bodies))) != len(bodies):
        raise ValueError("Cannot reuse a running world between conditions")
    _generated(net, tuple(seeds) * len(groups), bodies)
    return groups


def _goals(net, seeds, family):
    groups = [[ring.RingTrial(family, seed, kind) for seed in seeds] for kind in ("center", "ring")]
    groups.append([timed_goals._Reversal(family, seed) for seed in seeds])
    center, circle, reversal = _conditions(net, seeds, groups)
    rows = []
    for c, r, change in zip(center, circle, reversal, strict=True):
        scored = ring.scores(np.asarray(c.readings))
        rows.append(
            [
                scored["center"]["late"],
                ring.scores(np.asarray(r.readings))["ring"]["late"],
                scored["ring"]["late"],
                np.mean(change.body.scores[timed_goals.CUT :]),
            ]
        )
    return np.array(rows)


def _moving(net, seeds):
    groups = []
    for feedback in (True, False):
        bodies = [planning_check.Moving(seed, feedback=feedback) for seed in seeds]
        for body, seed in zip(bodies, seeds, strict=True):
            body.targets = timed_goals._targets(seed)
        groups.append(bodies)
    return np.array(
        [[np.mean(body.actual[timed_goals.CUT :]) for body in group] for group in _conditions(net, seeds, groups)]
    ).T


def _reversed(net, seeds, family):
    groups = [[cls(family, seed) for seed in seeds] for cls in (timed_goals._Reversal, preference.Previous)]
    actual, previous = _conditions(net, seeds, groups)
    rows = []
    for a, b in zip(actual, previous, strict=True):
        trace = np.asarray([a.body.scores, b.body.scores])
        end = timed_goals.CUT + 2
        if trace.shape != (2, 2 * timed_goals.CUT) or not np.array_equal(trace[0, :end], trace[1, :end]):
            raise ValueError("Reversal affected a command before its announcement through feedback")
        rows.append(preference.windows(trace))
    return np.stack(rows)


def group(net, seeds):
    """Equivalent to stacking full-rate duration.measure guard rows in the supplied seed order."""
    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("Expected at least one guard start")
    lag = np.stack(
        [np.stack([_delayed(net, seeds, b, d) for b in guards.MAIN], axis=1) for d in guards.SCENARIOS], axis=1
    )
    switch = np.stack([_switched(net, seeds, b) for b in motor_switch.BODIES], axis=1)
    goals = np.stack([_goals(net, seeds, f) for f in ring.FAMILIES], axis=1)
    moving = _moving(net, seeds)
    reversal = np.stack([_reversed(net, seeds, f) for f in ring.FAMILIES], axis=1)
    if not np.array_equal(goals[..., -1], reversal[..., 0, -1]):
        raise ValueError("The two truthful hidden goal visits diverged")
    return lag, switch, goals, moving, reversal
