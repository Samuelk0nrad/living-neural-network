"""One-way flow from simulator to learner, plus isolated no-interference controls."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from ..transfer.heldout import Trial
from ..transfer.model import GRID
from .worlds import Batch

ROUTE = (0, 1, 0, 2, 1, 0)
STEPS = 200
EARLY = 50


class GeneratedBody:
    """Single instance of a generator for evaluation, with no learner access to its internals."""

    def __init__(self, family, seed, *, sensors=2, motors=2):
        rng = np.random.default_rng([seed, 81])
        self.world = Batch(rng, 1, family=family, sensors=sensors, motors=motors)
        self.motors = motors
        self.crashes = 0

    @property
    def observation(self):
        return self.world.observation[0]

    def step(self, action):
        return float(self.world.step(action[None])[0])


def standard_bodies(seed):
    return [Trial("arm", seed), Trial("delayed_arm", seed + 100_000), Trial("raw_drone", seed + 200_000)]


def schedule(seed, visit, motors, steps, *, grid):
    """Fixed exploration draws and command proposals, independent of learner decisions."""
    rng = np.random.default_rng([seed, 50, visit])
    explore = rng.random(steps) < 0.15
    if visit == 0:
        explore[:8] = True
    commands = rng.uniform(-1, 1, (steps, motors))
    if grid:
        if motors != 2:
            raise ValueError("The original comparison grid needs two motors")
        choices = np.broadcast_to(GRID, (steps, *GRID.shape))
    else:
        draws = rng.uniform(-1, 1, (steps, 12, motors))
        choices = np.concatenate((np.zeros((steps, 1, motors)), draws, -draws), axis=1)
    return list(zip(explore, commands, choices, strict=True))


def visit_body(agent, body, draws, *, horizon, reward, last_reward, observer=None):
    """Return scores and the reward reading that belongs to this paused body's state."""
    before = body.observation
    if reward:
        before = np.append(before, last_reward)
    agent.connect(len(before), len(draws[0][1]))
    crashes = body.crashes
    scores = []
    for random, command, candidates in draws:
        if not random:
            command = agent.choose(before, candidates, horizon=horizon, reward=reward)
        last_reward = body.step(command)
        if observer is not None:
            # The action is final. The learner still has its exact pre-action state.
            observer(agent, before, command, random, last_reward, body.crashes - crashes)
        after = body.observation
        if reward:
            after = np.append(after, last_reward)
        if reward:
            agent.observe(command, after - before, before=before)
        else:
            agent.observe(command, after - before)
        scores.append(last_reward)
        before = after
    return {
        "early": float(np.mean(scores[:EARLY])),
        "mean": float(np.mean(scores)),
        "late": float(np.mean(scores[len(scores) // 2 :])),
        "crashes": body.crashes - crashes,
    }, last_reward


def lifetime(
    agent, seed, bodies, *, horizon=2, grid=True, reward=False, route=ROUTE, steps=STEPS, baseline=None, observer=None
):
    """Run a single learner without interruption. No-gap copies never feed back into it."""
    if baseline not in (None, "neutral", "random"):
        raise ValueError("Expected a neutral or random baseline")
    snapshots = {}
    rewards = [0.0] * len(bodies)
    rows = []
    for visit, idx in enumerate(route):
        body = bodies[idx]
        draws = schedule(seed, visit, getattr(body, "motors", 2), steps, grid=grid)
        if baseline is not None:
            # A neutral Baseline chooses zero even on the first eight decisions.
            draws = [(baseline == "random", command, choices) for _, command, choices in draws]
        options = {"horizon": horizon, "reward": reward, "last_reward": rewards[idx]}
        reference = None
        if idx in snapshots:
            copy_scores, _ = visit_body(snapshots.pop(idx), deepcopy(body), draws[:EARLY], **options)
            reference = copy_scores["early"]
        # Record only the continuing life. No private control actions enter its trace.
        result, rewards[idx] = visit_body(agent, body, draws, observer=observer, **options)
        rows.append({"body": idx, **result, "no_gap": reference})
        if idx in route[visit + 1 :]:
            snapshots[idx] = deepcopy(agent)
    return rows
