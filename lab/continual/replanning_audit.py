"""Audit one forced command followed by independent, closed-loop replanning on simulator copies."""

import json
from copy import deepcopy
from itertools import product

import numpy as np

from . import (
    candidates,
    command_interval,
    control_selection,
    demo,
    file_trials,
    ring,
    screen,
    selection,
    timed_goals,
)
from .context import ContextAgent
from .run import arguments, run

NAMES = (*screen.BODIES, *ring.FAMILIES)
STARTS = file_trials.DEVELOPMENT
STEPS = tuple(range(18, 236, 31))
TICKS = 4
HORIZONS = (12, 15)
WINDOW = max(HORIZONS)
SOURCE = file_trials.FOLDER / "data/replanning.json"
PRIMARY = 460
SECOND = 341
TAIL_OFFSET = 1_000_000


def load(init):
    filename, (_, ticks, variant, policy) = file_trials.FILES[init]
    if ticks != TICKS or policy != "radius-square" or variant != "p0.001":
        raise ValueError("Unexpected control or calibration recipe")
    return selection.configure(demo.load(file_trials.FOLDER / filename, centered=True), variant)


def menus(seed, motors):
    return [
        control_selection.transform(m, "radius-square")
        for m in command_interval.proposals(seed, motors, TICKS, "budget")
    ]


def world(name, seed):
    if name not in ring.FAMILIES:
        return screen.body(name, seed)
    body = ring.RingTrial(name, seed, "center")
    body.world.ticks = 1
    return timed_goals._Held(body)


def advance(agent, body, before, action):
    reward = body.step(action.copy(), ticks=TICKS)
    after = np.append(body.observation, reward)
    agent.observe(action, after - before, before=before)
    return after, reward


def record(model, body, seed, draws):
    """Complete an unchanged live visit and save the specified pre-action states."""
    agent = ContextAgent(model, "frozen", seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    rewards, snapshots = [], {}
    for step, menu in enumerate(draws):
        action = agent.choose(before, menu, horizon=2)
        if step in STEPS:
            saved = deepcopy(body)
            if isinstance(saved, timed_goals._Held):
                # These are write-only traces. Keep the physics, random stream and goal unchanged.
                saved.body.readings.clear()
                saved.body.commands.clear()
            state = agent.past.copy(), agent.memory.copy(), before.copy()
            chosen = int(np.flatnonzero(np.all(menu == action, axis=1))[0])
            snapshots[step] = saved, state, chosen
        before, reward = advance(agent, body, before, action)
        rewards.append(reward)
    return np.asarray(rewards), snapshots


def rollout(model, seed, saved, state, first, future):
    """Force the first action only. Future choices use this copy's own measurements."""
    body = deepcopy(saved)
    past, memory, before = state
    agent = ContextAgent(model, "frozen", seed)
    agent.connect(len(before), body.motors)
    agent.past, agent.memory = past.copy(), memory.copy()
    before, initial = advance(agent, body, before, first)
    rewards = [initial]
    for menu in future:
        action = agent.choose(before, menu, horizon=2)
        before, reward = advance(agent, body, before, action)
        rewards.append(reward)
    return np.asarray(rewards), int(body.crashes - saved.crashes)


def winner(values, original):
    """Never prefer a different command merely to break a tie."""
    tied = np.flatnonzero(values.max() - values <= candidates.TOLERANCE)
    return original if original in tied else int(tied[0])


def sample(models, seed, snapshot, t, draws, independent, rewards):
    saved, state, chosen = snapshot
    menu = draws[t]
    held = candidates.evaluate_candidates(saved, menu, ticks=TICKS)
    initial = []
    for j, command in enumerate(menu):
        path, _ = rollout(models[0], seed, saved, state, command, draws[t + 1 : t + WINDOW])
        if path[0] != held[j, 0]:
            raise ValueError("The first reward changed with a future command")
        initial.append(path)
    initial = np.asarray(initial)
    if not np.array_equal(initial[chosen], rewards[t : t + WINDOW]):
        raise ValueError("Replanning from the recorded state did not reproduce the original visit")
    choices = {"live": chosen, "short": winner(held.mean(axis=1), chosen)}
    source = {}
    for h in HORIZONS:
        means = initial[:, :h].mean(axis=1)
        choices[str(h)] = winner(means, chosen)
        source[str(h)] = means.tolist()
    checks = {}
    for init, model in zip((PRIMARY, SECOND), models, strict=True):
        outcomes = checks[str(init)] = {}
        for j in sorted(set(choices.values())):
            path, crashes = rollout(model, seed, saved, state, menu[j], independent[t + 1 : t + WINDOW])
            if path[0] != held[j, 0]:
                raise ValueError("The initial action must precede all replanning")
            outcomes[str(j)] = {
                **{str(h): float(path[:h].mean()) for h in HORIZONS},
                "crashes": crashes,
            }
    return {
        "step": t + 1,
        "down": bool(getattr(getattr(saved, "_world", None), "down", 0)),
        "choices": choices,
        "held": held.mean(axis=1).tolist(),
        "source": source,
        "checks": checks,
    }


def trial(name, seed):
    if name not in NAMES or seed not in STARTS:
        raise ValueError("Use the designated development bodies and starts")
    models = load(PRIMARY), load(SECOND)
    body = world(name, seed)
    draws = menus(seed, body.motors)
    rewards, states = record(models[0], body, seed, draws)
    if name in ring.FAMILIES:
        observed = ring.scores(np.asarray(body.body.readings))["center"]["late"]
    else:
        observed = float(rewards.mean())
    independent = menus(seed + TAIL_OFFSET, body.motors)
    samples = [sample(models, seed, states[t], t, draws, independent, rewards) for t in STEPS]
    return {"body": name, "seed": seed, "recorded": observed, "samples": samples}


def reference():
    raw = json.loads(file_trials.SOURCE.read_text())
    scores = {}
    for row in raw["runs"]:
        if row["init"] == PRIMARY:
            for visit in row["trials"]:
                scores[visit["body"], row["seed"]] = visit["mean"]
            for goal in row["goals"]:
                scores[goal["family"], row["seed"]] = goal["center"]
    return scores


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        list(product(NAMES, STARTS)),
        trial,
        bodies=NAMES,
        starts=STARTS,
        steps=STEPS,
        horizons=HORIZONS,
        ticks=TICKS,
        primary=PRIMARY,
        second=SECOND,
        tail_offset=TAIL_OFFSET,
    )
