"""Test whether mixed transition contexts improve the existing GRU."""

from __future__ import annotations

from copy import deepcopy
from itertools import product

import numpy as np

from .gated import RecurrentAgent, rmse
from .gated import fit as fit_gated
from .lifetime import ROUTE, lifetime, standard_bodies
from .memory import samples
from .progression import progression
from .run import arguments, run


def mix_suffixes(observations, actions, seed: int):
    """Shuffle complete action/delta suffixes within seeded groups of 32 episodes."""
    obs = np.asarray(observations)
    acts = np.asarray(actions)
    if (
        obs.ndim != 3
        or acts.ndim != 3
        or obs.shape[:2] != (acts.shape[0], acts.shape[1] + 1)
        or obs.shape[2:] != (2,)
        or acts.shape[2:] != (2,)
    ):
        raise ValueError("expected 2D observations and actions in episode sequences")
    delta = np.diff(obs, axis=1)
    mixed_actions, mixed_delta = acts.copy(), delta.copy()
    rng = np.random.default_rng([seed, 57])
    for start in range(0, len(acts), 32):
        stop = min(start + 32, len(acts))
        if stop - start < 2:
            continue
        cut = int(rng.integers(8, 25))
        sources = rng.permutation(stop - start) + start
        mixed_actions[start:stop, cut:] = acts[sources, cut:]
        mixed_delta[start:stop, cut:] = delta[sources, cut:]
    pseudo_obs = np.concatenate((np.zeros((len(acts), 1, 2)), np.cumsum(mixed_delta, axis=1)), axis=1)
    return pseudo_obs, mixed_actions


def train_switch(init: int, episodes: int = 4096):
    observations, actions = samples(init, 1, episodes)
    pseudo_obs, mixed_actions = mix_suffixes(observations, actions, init)
    return fit_gated(pseudo_obs, mixed_actions, init, width=32)


def returns(init: int, episodes: int = 4096):
    source = samples(init, 3, 32)
    model = train_switch(init, episodes)
    before = rmse(model, *source)
    lives = []
    for seed in range(3000 + init * 4, 3004 + init * 4):
        for method in ("frozen", "slow"):
            agent = RecurrentAgent(deepcopy(model), method, seed)
            visits = lifetime(agent, seed, standard_bodies(seed))
            lives.append({"seed": seed, "method": method, "visits": visits, "after": rmse(agent.model, *source)})
    return {
        "model": "switch_gru",
        "init": init,
        "parameters": sum(weight.size for weight in model.weights),
        "before": before,
        "lives": lives,
    }


def arrivals(init: int, episodes: int = 4096):
    model = train_switch(init, episodes)
    rows = []
    for method in ("frozen", "slow"):
        lives = [
            {
                "seed": seed,
                "method": method,
                "visits": progression(RecurrentAgent(deepcopy(model), method, seed), seed),
            }
            for seed in range(7000 + (init - 10) * 8, 7008 + (init - 10) * 8)
        ]
        rows.append(
            {"init": init, "model": "switch_gru", "parameters": sum(w.size for w in model.weights), "lives": lives}
        )

    original = fit_gated(*samples(init, 1, episodes), init, width=32)
    lives = []
    for seed in range(7000 + (init - 10) * 8, 7008 + (init - 10) * 8):
        agent = RecurrentAgent(deepcopy(original), "frozen", seed)
        lives.append({"seed": seed, "method": "frozen", "visits": progression(agent, seed)})
    rows.append({"init": init, "model": "gated", "parameters": sum(w.size for w in original.weights), "lives": lives})
    return rows


def main(argv=None):
    parser = arguments(__doc__)
    parser.add_argument("--study", choices=("returns", "arrivals"), required=True)
    parser.add_argument("--episodes", type=int, default=4096)
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.study == "returns":
        jobs = list(product(range(3), [args.episodes]))
        run(args, jobs, returns, study=args.study, episodes=args.episodes, route=ROUTE)
    else:
        jobs = list(product(range(10, 16), [args.episodes]))
        run(args, jobs, arrivals, flatten=True, study=args.study, episodes=args.episodes)


if __name__ == "__main__":
    main()
