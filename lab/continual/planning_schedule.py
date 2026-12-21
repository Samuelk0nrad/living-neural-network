"""Compare forced exploration with planning from the first observation on selection seeds."""

from itertools import product
from pathlib import Path

import numpy as np

from . import demo, ring, screen, selection, soft_planning, transfer_check, units
from .context import ContextAgent
from .core import advance
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run

# All training weights are fixed. Every schedule uses the same candidate menu
# and random commands by absolute time, including in the two feedback worlds.
CASES = {
    "scheduled": (8, 0.15, 0, 0),
    "immediate": (0, 0, 0, 0),
    "opening": (8, 0, 0, 0),
    "first": (1, 0, 0, 0),
    "sparse": (0, 0.05, 0, 0),
    "ongoing": (0, 0.15, 0, 0),
    "cold": (0, 0, 0.00001, 0),
    "soft": (0, 0, 0.0002, 0),
    "posterior-small": (0, 0, 0, 0.1),
    "posterior-medium": (0, 0, 0, 0.3),
    "posterior": (0, 0, 0, 1.0),
}


def draws(seed, motors, opening, probability):
    if not 0 <= opening <= STEPS or not 0 <= probability <= 1:
        raise ValueError("Invalid exploration schedule")
    original = schedule(seed, 0, motors, STEPS, grid=False)
    # These are precisely the uniforms used before forcing the opening in schedule().
    mask = np.random.default_rng([seed, 50, 0]).random(STEPS) < probability
    mask[:opening] = True
    return [(e, u, choices) for e, (_, u, choices) in zip(mask, original, strict=True)]


class PosteriorAgent(ContextAgent):
    """Sample uncertainty in the local reward fit, sharing one draw across all actions."""

    def __init__(self, net, seed, scale):
        super().__init__(net, "frozen", seed)
        self.rng = np.random.default_rng([seed, 1606])
        self.scale = scale

    def forecasts(self, observation, candidates, *, horizon):
        net = self.model
        weights, bias, gain = net.adjust(self.memory, self.past)
        valid = self.memory[:, -1].astype(bool)
        if self.scale and valid.any():
            history = self.memory[valid]
            values, _, feats, _ = net._features(history[:, :-2], gain)
            design = feats.reshape(len(history), -1)
            design /= np.sqrt(design.shape[1])
            design = np.column_stack((design, np.ones(len(history))))
            kernel = design @ design.T + np.eye(len(history)) * net.penalty
            delta = history[:, -2] - values
            # Estimate residual scale under the same kernel as the existing
            # temporary ridge fit. Perturb its mean by a conditional Gaussian.
            prior = self.rng.normal(size=design.shape[1])
            noisy = design @ prior + np.sqrt(net.penalty) * self.rng.normal(size=len(history))
            solved = np.linalg.solve(kernel, np.column_stack((delta, noisy)))
            amplitude = np.sqrt(max(0, delta @ solved[:, 0]) / len(history))
            perturbation = (self.scale * amplitude) * (prior - design.T @ solved[:, 1])
            weights = weights + perturbation[:-1]
            bias += perturbation[-1]
        scores = []
        readings = observation[:-1]
        past = self.past
        for t in range(horizon):
            delta = net.dynamics.predict(past, candidates)
            readings = readings + delta
            scores.append(net.score(readings, (weights, bias, gain)))
            if t + 1 < horizon:
                past = advance(past, candidates, delta)
        return np.stack(scores, axis=1)


def visit(net, body, seed, case):
    opening, probability, temperature, noise = CASES[case]
    if noise:
        agent = PosteriorAgent(net, seed, noise)
    elif temperature:
        agent = soft_planning.SoftAgent(net, seed, temperature)
    else:
        agent = ContextAgent(net, "frozen", seed)
    draw = draws(seed, body.motors, opening, probability)
    return visit_body(agent, body, draw, horizon=2, reward=True, last_reward=0)[0]


def objectives(model, family, seed, case, *, evaluate=visit):
    center = ring.RingTrial(family, seed, "center")
    circle = ring.RingTrial(family, seed, "ring")
    reversal = units.UnitBody(family, seed, "original")
    a, b, c = [evaluate(model, obj, seed, case) for obj in (center, circle, reversal)]
    cross = ring.scores(np.asarray(center.readings))["ring"]["late"]
    return {
        "family": family,
        "seed": seed,
        "center": a["late"],
        "ring": b["late"],
        "cross": cross,
        "reversal": c["late"],
    }


def measure(init, case, archives):
    if init not in selection.INITS:
        raise ValueError("Use selection seeds only")
    start = 44000 + (init - selection.INITS[0]) * selection.LIVES
    seeds = range(start, start + selection.LIVES)
    net = demo.load(Path(archives) / f"{transfer_check.CANDIDATE}-{init}.npz", centered=True)
    model = selection.configure(net, transfer_check.CALIBRATION)
    trials = [
        {"body": name, "seed": i, **visit(model, screen.body(name, i), i, case)}
        for name, i in product(screen.BODIES, seeds)
    ]
    goals = [objectives(model, f, i, case) for f, i in product(ring.FAMILIES, seeds)]
    return {"init": init, "case": case, "trials": trials, "goals": goals}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=screen.ROOT / "extra")
    args = parser.parse_args()
    jobs = [(i, case, args.archives) for i, case in product(selection.INITS, CASES)]
    run(args, jobs, measure, cases=CASES, bodies=screen.BODIES, families=ring.FAMILIES, lives=selection.LIVES)
