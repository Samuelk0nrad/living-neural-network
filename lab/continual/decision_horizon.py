"""Audit ten-step consequences on fixed pre-action states, without changing any live command."""

from copy import copy, deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from . import candidates, context_learning, demo, reached_branches, screen
from .context import ContextAgent
from .core import advance
from .lifetime import STEPS, schedule
from .run import arguments, run

BODIES = ("quad", "cartpole", "raw_drone", "tracker")
HORIZONS = (2, 5, 10)
WINDOW = max(HORIZONS)
THRESHOLD = 0.05


def branch_scores(body, proposals, recorded, hold):
    """Try each proposal for one or two steps, then replay an identical recorded tail."""
    if hold not in (1, 2) or recorded.shape != (WINDOW, body.motors):
        raise ValueError("Expected ten recorded commands and a one- or two-step intervention")
    if proposals.ndim != 2 or not len(proposals) or proposals.shape[1] != body.motors:
        raise ValueError("Expected one proposal matrix with a column per motor")
    rewards = np.empty((len(proposals), WINDOW))
    for j, proposal in enumerate(proposals):
        branch = deepcopy(body)
        for t in range(WINDOW):
            command = proposal if t < hold else recorded[t]
            rewards[j, t] = branch.step(command.copy())
    return rewards


def replan(body, model, state, proposals, draws, seed):
    """Release each branch to a private copy of the old controller after the second command."""
    past, memory, initial = state
    rewards = np.empty((len(proposals), len(draws)))
    for j, proposal in enumerate(proposals):
        branch = deepcopy(body)
        agent = ContextAgent(copy(model), "frozen", seed)
        before = initial.copy()
        agent.connect(len(before), body.motors)
        agent.past, agent.memory = past.copy(), memory.copy()
        for t, (exploring, command, options) in enumerate(draws):
            if t < 2:
                command = proposal
            elif not exploring:
                command = agent.choose(before, options, horizon=2)
            rewards[j, t] = branch.step(command.copy())
            after = np.append(branch.observation, rewards[j, t])
            agent.observe(command, after - before, before=before)
            before = after
    return rewards


def forecast(model, state, proposals, recorded):
    """Replay the same command sequence in the frozen predictor, with only the initial real history."""
    past, memory, before = state
    readings = before[:-1]
    correction = model.adjust(memory, past)
    rewards = np.empty((len(proposals), WINDOW))
    for t in range(WINDOW):
        commands = proposals if t < 2 else np.broadcast_to(recorded[t], proposals.shape)
        change = model.dynamics.predict(past, commands)
        readings = readings + change
        rewards[:, t] = model.score(readings, correction)
        past = advance(past, commands, change)
    return rewards


def record(models, body, seed):
    """Complete an ordinary centered visit. No branch simulation occurs during control."""
    draws = schedule(seed, 0, body.motors, STEPS, grid=False)
    sampled = candidates.sample_steps(draws[: STEPS - WINDOW + 1])
    before = np.append(body.observation, 0.0)
    agent = ContextAgent(models["centered"], "frozen", seed)
    agent.connect(len(before), body.motors)
    states, actions, rewards = [], [], []
    for t, (exploring, action, proposals) in enumerate(draws):
        if not exploring:
            action = agent.choose(before, proposals, horizon=2)
        if t in sampled:
            choices = {}
            for name, model in models.items():
                observer = copy(agent)
                observer.model = model
                choices[name] = int(observer.forecasts(before, proposals, horizon=2).sum(axis=1).argmax())
            if not np.array_equal(action, proposals[choices["centered"]]):
                raise RuntimeError("The previous controller's recorded choice changed")
            state = agent.past.copy(), agent.memory.copy(), before.copy()
            states.append((t, deepcopy(body), proposals.copy(), state, choices))
        reward = body.step(action)
        actions.append(action.copy())
        rewards.append(reward)
        after = np.append(body.observation, reward)
        agent.observe(action, after - before, before=before)
        before = after
    return np.asarray(actions), np.asarray(rewards), states


def trial(models, name, seed):
    """Compare two models on identical prefixes and audit outcomes only after the visit."""
    models = {key: copy(value) for key, value in models.items()}
    for model in models.values():
        model.gains = None
    body = screen.body(name, seed)
    actions, rewards, states = record(models, body, seed)
    draws = schedule(seed, 0, body.motors, STEPS, grid=False)
    samples = []
    for t, saved, proposals, state, choices in states:
        commands = actions[t : t + WINDOW]
        original = choices["centered"]
        forecast_scores = forecast(models["combined"], state, proposals, commands)
        if forecast_scores[:, :2].sum(axis=1).argmax() != choices["combined"]:
            raise RuntimeError("Forecast replay changed the combined controller's two-step choice")
        scores = branch_scores(saved, proposals, commands, 2)
        single = branch_scores(saved, proposals, commands, 1)
        feedback = replan(saved, models["centered"], state, proposals, draws[t : t + WINDOW], seed)
        if not np.array_equal(feedback[:, :2], scores[:, :2]):
            raise RuntimeError("The continuation changed the initial intervention")
        if scores[original, 0] != rewards[t] or not np.array_equal(single[original], rewards[t : t + WINDOW]):
            raise RuntimeError("A branch failed to reproduce the original rewards")
        samples.append(
            {
                "step": t + 1,
                "down": bool(getattr(saved._world, "down", 0)),
                "choices": choices,
                "predicted": {str(h): int(forecast_scores[:, :h].mean(axis=1).argmax()) for h in HORIZONS},
                "held": {str(h): scores[:, :h].mean(axis=1).tolist() for h in HORIZONS},
                "single": {str(h): single[:, :h].mean(axis=1).tolist() for h in HORIZONS},
                "feedback": {str(h): feedback[:, :h].mean(axis=1).tolist() for h in HORIZONS},
            }
        )
    return {"body": name, "seed": seed, "mean": float(rewards.mean()), "crashes": body.crashes, "samples": samples}


def summarize(samples, continuation="held", horizon=10):
    """Reward per step, on the same prefixes. Give short-horizon ties their best longer outcome."""
    if not samples:
        return None
    short = np.asarray([s[continuation]["2"] for s in samples])
    longer = np.asarray([s[continuation][str(horizon)] for s in samples])
    row = np.arange(len(samples))
    old = [s["choices"]["centered"] for s in samples]
    new = [s["choices"]["combined"] for s in samples]
    best = short.max(axis=1)
    tied = best[:, None] - short <= candidates.TOLERANCE
    long_best = longer.max(axis=1)
    long_tied = long_best[:, None] - longer <= candidates.TOLERANCE
    loss = long_best - np.where(tied, longer, -np.inf).max(axis=1)
    short_cost = best - np.where(long_tied, short, -np.inf).max(axis=1)
    result = {
        "n": len(samples),
        "old_gap": float((best - short[row, old]).mean()),
        "new_gap": float((best - short[row, new]).mean()),
        "long_old_gap": float((long_best - longer[row, old]).mean()),
        "long_new_gap": float((long_best - longer[row, new]).mean()),
        "short_loss": float(loss.mean()),
        "short_cost": float(short_cost.mean()),
        "disjoint": int((loss > candidates.TOLERANCE).sum()),
        "costly": int((loss >= THRESHOLD).sum()),
    }
    if continuation == "held":
        predicted = [s["predicted"][str(horizon)] for s in samples]
        result["forecast_gain"] = float((longer[row, predicted] - longer[row, new]).mean())
    if continuation == "feedback":
        # Test whether labels obtained cheaply by replay would still be useful when
        # a controller reacts. Average over fixed-tail ties without seeing feedback.
        replay = np.asarray([s["held"][str(horizon)] for s in samples])
        winners = replay.max(axis=1, keepdims=True) - replay <= candidates.TOLERANCE
        transferred = np.mean(longer, axis=1, where=winners)
        result["replay_gain"] = float((transferred - longer[row, new]).mean())
    return result


def report(runs, *, active=False):
    """Pool equal samples per visit before any optional filtering on initial reset state."""
    for name in BODIES:
        samples = [
            s
            for run in runs
            for visit in run["trials"]
            if visit["body"] == name
            for s in visit["samples"]
            if not active or not s["down"]
        ]
        for key, horizon in product(("held", "single", "feedback"), HORIZONS[1:]):
            yield name, key, horizon, summarize(samples, key, horizon)


def measure(init, cache=None):
    seeds = screen.seeds(init)
    if cache is None:
        previous, _ = screen.fit(init)
        future, _ = reached_branches.fit(init, "future", zero=True, strength=60.0)
    else:
        previous = demo.load(cache / f"centered-{init}.npz", centered=True)
        future = demo.load(cache / f"fork-{init}.npz", centered=True)
    models = {"centered": previous, "combined": context_learning.calibrate(future, "full-slope")}
    trials = [trial(models, name, seed) for name, seed in product(BODIES, seeds)]
    return {"init": init, "trials": trials}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--from-cache", type=Path, help="Reuse development checkpoint pairs")
    args = parser.parse_args()
    run(
        args,
        [(i, args.from_cache) for i in screen.INITS],
        measure,
        bodies=BODIES,
        horizons=HORIZONS,
        samples=candidates.SAMPLES,
        threshold=THRESHOLD,
    )
