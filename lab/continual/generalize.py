"""Variable channels and reward-only control with one predictor for every layout."""

from __future__ import annotations

from copy import deepcopy
from itertools import product

import numpy as np

from ..transfer.evaluate import rmse
from .core import Agent, train, transitions
from .data import SHAPES, datasets, with_reward
from .lifetime import STEPS, GeneratedBody, lifetime, schedule, visit_body
from .ports import PortPredictor
from .run import arguments, run
from .wired import PUBLIC, Wired

# These layouts are evaluation contexts only. The first is a familiar size.
LAYOUTS = {"slide": (2, 2), "lattice": (3, 1), "rotors": (8, 2), "contact": (5, 4)}
CHANGING = ("cartpole", "arm", "quad")
POLICIES = ("neutral", "random", "scratch", "frozen", "slow", "online", "longer")


def make_body(name, seed):
    if name in PUBLIC:
        return Wired(name, seed)
    sensors, motors = LAYOUTS[name]
    return GeneratedBody(name, seed, sensors=sensors, motors=motors)


class Baseline:
    def connect(self, sensors, motors):
        pass

    def choose(self, observation, candidates, **options):
        return np.zeros(candidates.shape[1])

    def observe(self, action, change, *, before=None):
        pass


class SuppliedGoal(Agent):
    """Privileged control only for generated bodies, to isolate the choice of objective."""

    def choose(self, observation, candidates, *, horizon, reward):
        change = self.imagine(candidates, horizon)[-1]
        distance = np.sum((observation[:2] + change[:, :2]) ** 2, axis=1)
        return candidates[np.argmin(distance)].copy()


def test_body(name, seed, model, init):
    body = make_body(name, seed)
    draws = schedule(seed, 0, body.motors, STEPS, grid=False)
    read = [body.observation]
    commands, rewards = [], []
    replay = deepcopy(body)
    for _, action, _ in draws:
        rewards.append(replay.step(action))
        commands.append(action)
        read.append(replay.observation)
    sensory = with_reward(np.array([read]), np.array([rewards]))
    past, action, change = transitions(sensory, np.array([commands]), model.history)
    residual = model.predict(past, action) - change
    result = {
        "seed": seed,
        "name": name,
        "sensors": len(body.observation),
        "motors": body.motors,
        "reading": rmse(residual[:, :-1]),
        "persistence": rmse(change[:, :-1]),
        "reward": rmse(residual[:, -1]),
        "stable_reward": rmse(change[:, -1]),
    }
    methods = POLICIES + (("supplied",) if name in LAYOUTS else ())
    controls = {}
    for method in methods:
        options = {"horizon": 4 if method == "longer" else 2, "reward": True, "last_reward": 0}
        if method in ("random", "neutral"):
            policy = Baseline()
            commands = [(method == "random", a, candidates) for _, a, candidates in draws]
        else:
            commands = draws
            training = {"scratch": "online", "longer": "slow", "supplied": "slow"}.get(method, method)
            net = PortPredictor(init, width=model.width) if method == "scratch" else deepcopy(model)
            policy = (SuppliedGoal if method == "supplied" else Agent)(net, training, seed)
        controls[method], _ = visit_body(policy, deepcopy(body), commands, **options)
    result["control"] = controls
    return result


def switching(seed, model):
    bodies = [make_body(name, seed + 100_000 * i) for i, name in enumerate(CHANGING)]
    runs = {}
    for method in ("slow", "frozen", "online"):
        agent = Agent(deepcopy(model), method, seed)
        runs[method] = lifetime(agent, seed, deepcopy(bodies), grid=False, reward=True)
    return {"seed": seed, "visits": runs}


def measure(init, episodes, lives):
    model = PortPredictor(init, width=48)
    training = datasets(init, episodes, shapes=SHAPES, reward=True)
    steps = train(model, training, init, epochs=8)
    seeds = range(6000 + init * lives, 6000 + (init + 1) * lives)
    return {
        "init": init,
        "updates": steps,
        "parameters": sum(w.size for w in model.weights),
        "trials": [test_body(name, seed, model, init) for name, seed in product((*LAYOUTS, *PUBLIC), seeds)],
        "lifetimes": [switching(seed + 500, model) for seed in seeds],
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--episodes", type=int, default=4096)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--lives", type=int, default=4)
    args = parser.parse_args()
    if min(args.seeds, args.lives) < 1:
        parser.error("budgets must be positive")
    jobs = [(seed, args.episodes, args.lives) for seed in range(args.seeds)]
    run(args, jobs, measure, episodes=args.episodes, shapes=SHAPES, changing=CHANGING)
