"""Measure foregone reward by simulating every proposed command on the same paused body."""

from copy import copy, deepcopy
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from . import balanced
from .context import ContextAgent
from .lifetime import EARLY, STEPS, schedule
from .run import arguments, run
from .wired import PUBLIC, Wired

INITS = range(310, 316)
LIVES = 4
SAMPLES = 12
HORIZON = 2
TOLERANCE = 1e-12


def _forks(body, proposals, *, reverse=False, record=False, ticks=None):
    commands = np.asarray(proposals, dtype=float)
    if commands.ndim != 2 or not len(commands) or commands.shape[1] != getattr(body, "motors", 2):
        raise ValueError("Expected a nonempty matrix with one column per motor")
    if not np.isfinite(commands).all():
        raise ValueError("Every proposed command must be finite")
    rewards = np.empty((len(commands), HORIZON))
    readings = np.empty((*rewards.shape, len(body.observation))) if record else None
    duration = {} if ticks is None else {"ticks": ticks}
    for i, proposal in enumerate(commands):
        fork = deepcopy(body)
        for t in range(HORIZON):
            rewards[i, t] = fork.step(-proposal if reverse else proposal.copy(), **duration)
            if record:
                readings[i, t] = fork.observation
    return rewards, readings


def evaluate_candidates(body, proposals, *, reverse=False, ticks=None) -> np.ndarray:
    """Two actual rewards per command, each held twice on a fresh copy of the input body."""
    return _forks(body, proposals, reverse=reverse, ticks=ticks)[0]


def sample_steps(draws):
    """Zero-based decision numbers chosen by planned rank before looking at any state."""
    plans = np.flatnonzero([not explore for explore, _, _ in draws])
    if len(plans) < SAMPLES:
        raise ValueError("Too few planned decisions to sample")
    indices = np.rint(np.linspace(0, len(plans) - 1, num=SAMPLES)).astype(int)
    return set(plans[indices].tolist())


def inspect_plan(body, agent, before, proposals, chosen, step):
    """The learner has already chosen. Only the diagnostic sees the simulator branches."""
    prediction = agent.forecasts(before, proposals, horizon=HORIZON).mean(axis=1)
    index = int(prediction.argmax())
    if not np.array_equal(proposals[index], chosen):
        raise RuntimeError("The audit changed the recorded model choice")
    adjustment = agent.model.adjust(agent.memory, agent.past)
    down = bool(getattr(body._world, "down", 0))
    outcomes, readings = _forks(body, proposals, record=True)
    # Keep the pre-action correction for both steps, exactly as in ContextAgent.forecasts.
    scores = [agent.model.score(readings[:, t], adjustment) for t in range(HORIZON)]
    rescored = np.mean(scores, axis=0)
    return {
        "step": step,
        "down": down,
        "chosen": index,
        "measured": int(rescored.argmax()),
        "predicted": prediction.tolist(),
        "actual": outcomes.mean(axis=1).tolist(),
        "rescored": rescored.tolist(),
    }, outcomes[index, 0]


def summarize(samples):
    if not samples:
        return None
    actual = np.asarray([s["actual"] for s in samples])
    predicted = np.asarray([s["predicted"] for s in samples])
    indices = np.arange(len(samples))
    chosen = actual[indices, [s["chosen"] for s in samples]]
    measured = actual[indices, [s["measured"] for s in samples]]
    best = actual.max(axis=1)
    return {
        "n": len(samples),
        "chosen": float(chosen.mean()),
        "zero": float(actual[:, 0].mean()),
        "random": float(actual[:, 1:].mean()),
        "best": float(best.mean()),
        "measured": float(measured.mean()),
        "regret": float((best - chosen).mean()),
        "rmse": float(np.sqrt(np.mean((predicted - actual) ** 2))),
        "exact": float(np.mean(best - chosen <= TOLERANCE)),
        "tied": float(np.mean(np.ptp(actual, axis=1) <= TOLERANCE)),
    }


def trial(model, name, seed):
    body = Wired(name, seed)
    draws = schedule(seed, 0, body.motors, STEPS, grid=False)
    sampled = sample_steps(draws)
    agent = ContextAgent(copy(model), "frozen", seed)
    agent.model.gains = None
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    samples, rewards = [], []
    for t, (explore, command, proposals) in enumerate(draws):
        if not explore:
            command = agent.choose(before, proposals, horizon=HORIZON)
        if t in sampled:
            row, expected = inspect_plan(body, agent, before, proposals, command, t + 1)
            samples.append(row)
        reward = body.step(command)
        if t in sampled and reward != expected:
            raise RuntimeError("The chosen fork and the live body disagree on the first command")
        # The real trajectory contributes exactly one observation, including after a fork.
        after = np.append(body.observation, reward)
        agent.observe(command, after - before, before=before)
        before = after
        rewards.append(reward)
    return {
        "body": name,
        "seed": seed,
        "mean": float(np.mean(rewards)),
        "early": float(np.mean(rewards[:EARLY])),
        "late": float(np.mean(rewards[len(rewards) // 2 :])),
        "crashes": body.crashes,
        "plans": sum(not explore for explore, _, _ in draws),
        "samples": samples,
        "all": summarize(samples),
        "active": summarize([s for s in samples if not s["down"]]),
    }


def measure(init, *, archive=None):
    model, steps = balanced.fit(init, "motion", True)
    if archive and init == INITS.start:
        from .demo import save

        save(model, archive)
    first = 41000 + (init - INITS.start) * LIVES
    return {
        "init": init,
        "parameters": sum(w.size for w in model.weights),
        "updates": steps,
        "trials": [trial(model, body, seed) for body, seed in product(PUBLIC, range(first, first + LIVES))],
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archive", type=Path, help="Save the first fit used for the command comparisons")
    args = parser.parse_args()
    run(
        args,
        [(i,) for i in INITS],
        partial(measure, archive=args.archive),
        public=PUBLIC,
        samples=SAMPLES,
        horizon=HORIZON,
        episodes=balanced.EPISODES,
        epochs=balanced.PASSES,
        shapes=balanced.SHAPES,
    )
