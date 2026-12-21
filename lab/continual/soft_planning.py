"""Development comparison of reward-weighted commands and greedy selection."""

from itertools import product
from pathlib import Path

import numpy as np

from . import demo, ring, screen, selection, units
from .context import ContextAgent
from .generalize import Baseline
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run

TEMPERATURES = (None, 0.0, 0.0001, 0.001, 0.003, 0.01, 0.03, 0.1)
SCHEDULES = ("scheduled", "none", "eight")
ARCHIVES = screen.ROOT / "delayed"
# Shortlist chosen after inspecting the first development grid.
FOLLOW_UP = {
    "absolute": (0.00001, 0.00003, 0.00005, 0.0002, 0.0003),
    "forecast": (0.02, 0.05, 0.1, 0.2),
    "reward": (0.001, 0.003, 0.01, 0.03),
}
GOAL_CASES = (
    (0.0, "scheduled"),
    (0.0001, "scheduled"),
    (0.0002, "scheduled"),
    (0.0, "none"),
    (0.00001, "none"),
    (0.0002, "none"),
)


class SoftAgent(ContextAgent):
    """Average commands under a softmax of their mean predicted rewards."""

    def __init__(self, model, seed, temperature, scale="absolute"):
        if scale not in FOLLOW_UP:
            raise ValueError(f"Unknown temperature scale {scale!r}")
        self.scale = scale
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("Temperature must be finite and nonnegative")
        super().__init__(model, "frozen", seed)
        self.temperature = temperature

    def choose(self, observation, candidates, *, horizon, reward=True):
        if not self.temperature:
            return super().choose(observation, candidates, horizon=horizon, reward=reward)
        scores = self.forecasts(observation, candidates, horizon=horizon).mean(axis=1)
        temperature = self.temperature
        if self.scale == "forecast":
            temperature *= scores.std()
        elif self.scale == "reward":
            recent = self.memory[self.memory[:, -1].astype(bool), -2]
            temperature *= recent.std() if len(recent) else 0
        if not temperature:
            return candidates[scores.argmax()].copy()
        weights = np.exp((scores - scores.max()) / temperature)
        # The schedule gives zero, twelve draws and their exact negatives.
        # Pair them before summing so ties cancel exactly, even at cold start.
        half = len(weights) // 2
        pos = candidates[1 : half + 1]
        if not candidates[0].any() and np.array_equal(pos, -candidates[half + 1 :]):
            return (weights[1 : half + 1] - weights[half + 1 :]) @ pos / weights.sum()
        return weights @ candidates / weights.sum()


def commands(seed, motors, exploration):
    draws = schedule(seed, 0, motors, STEPS, grid=False)
    if exploration == "scheduled":
        return draws
    if exploration not in ("eight", "none"):
        raise ValueError(f"Unknown exploration schedule {exploration!r}")
    prefix = 8 if exploration == "eight" else 0
    return [(i < prefix, action, proposals) for i, (_, action, proposals) in enumerate(draws)]


def visit(model, body, seed, temperature, exploration="scheduled", *, scale="absolute"):
    """Use None for zero planned commands and 0.0 for the original greedy planner."""
    agent = Baseline() if temperature is None else SoftAgent(model, seed, temperature, scale)
    draws = commands(seed, body.motors, exploration)
    effort = []

    def record(agent, before, action, random, reward, crashes):
        if not random:
            effort.append(np.mean(action**2))

    scores, _ = visit_body(agent, body, draws, horizon=2, reward=True, last_reward=0, observer=record)
    return {**scores, "plans": len(effort), "planned_power": float(np.mean(effort))}


def load(init, archives=ARCHIVES):
    screen.seeds(init)
    net = demo.load(Path(archives) / f"2-zero-1.0-{init}.npz", centered=True)
    return selection.configure(net, "p0.001")


def measure(init, temperature, exploration, archives=ARCHIVES, scale="absolute"):
    model = load(init, archives)
    trials = [
        {
            "body": name,
            "seed": seed,
            **visit(model, screen.body(name, seed), seed, temperature, exploration, scale=scale),
        }
        for name, seed in product(screen.BODIES, screen.seeds(init))
    ]
    return {"init": init, "scale": scale, "temperature": temperature, "exploration": exploration, "trials": trials}


def changed(model, family, seed, temperature, exploration):
    """Score paired feedback and reversal on fresh visits, after issuing all commands."""
    center = ring.RingTrial(family, seed, "center")
    correct = ring.RingTrial(family, seed, "ring")
    reversal = units.UnitBody(family, seed, "original")
    visit(model, center, seed, temperature, exploration)
    visit(model, correct, seed, temperature, exploration)
    other = ring.scores(np.array(center.readings))
    return {
        "center": other["center"]["late"],
        "cross": other["ring"]["late"],
        "ring": ring.scores(np.array(correct.readings))["ring"]["late"],
        "reversal": visit(model, reversal, seed, temperature, exploration)["late"],
    }


def goals(init, temperature, exploration, archives=ARCHIVES):
    model = load(init, archives)
    rows = [
        {"family": name, "seed": seed, **changed(model, name, seed, temperature, exploration)}
        for name, seed in product(ring.FAMILIES, screen.seeds(init))
    ]
    return {"init": init, "temperature": temperature, "exploration": exploration, "goals": rows}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--follow-up", action="store_true", help="Screen lower and adaptive temperatures")
    stage.add_argument("--goals", action="store_true", help="Test changed goals on a shortlist")
    args = parser.parse_args()
    if args.goals:
        jobs = [(i, t, mode, args.archives) for i, (t, mode) in product(screen.INITS, GOAL_CASES)]
        run(args, jobs, goals, families=ring.FAMILIES, steps=STEPS, calibration="p0.001")
    elif args.follow_up:
        jobs = [
            (i, t, mode, args.archives, scale)
            for i, scale in product(screen.INITS, FOLLOW_UP)
            for t, mode in product(FOLLOW_UP[scale], ("none", "scheduled") if scale == "absolute" else ("none",))
        ]
    else:
        jobs = list(product(screen.INITS, TEMPERATURES, SCHEDULES, (args.archives,)))
    if not args.goals:
        run(args, jobs, measure, bodies=screen.BODIES, steps=STEPS, calibration="p0.001")
