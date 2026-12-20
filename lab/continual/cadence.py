"""Cross training switch frequency with fixed versus varied switch timing."""

from __future__ import annotations

from copy import deepcopy
from itertools import pairwise, product

import numpy as np

from .gated import fit, rmse
from .lifetime import ROUTE
from .memory import samples
from .memory_probe import return_life
from .progression import progression
from .recurrent import RecurrentAgent
from .run import arguments, run

INITS = range(140, 146)
EPISODES = 4096
EPOCHS = 6
CONDITIONS = ("ordinary", "one_fixed", "one_varied", "three_fixed", "three_varied")
METHODS = ("frozen", "slow")


def boundaries(seed, group, switches, timing):
    """Return seeded group-level boundaries between transitions."""
    if switches not in (1, 3) or timing not in ("fixed", "varied"):
        raise ValueError("switches must be 1 or 3 and timing must be fixed or varied")
    if timing == "fixed":
        return (16,) if switches == 1 else (8, 16, 24)
    rng = np.random.default_rng([seed, 831, group, switches])
    if switches == 1:
        return (int(rng.choice((8, 12, 16, 20, 24))),)
    return tuple(sorted(int(v) for v in rng.choice(np.arange(4, 29, 4), size=3, replace=False)))


def donor_maps(seed, groups, switches):
    """Make donor derangements independent of timing/cut schedules."""
    maps = []
    for group in range(groups):
        previous = None
        group_maps = []
        target = np.arange(group * 32, (group + 1) * 32)
        for boundary_index in range(switches):
            rng = np.random.default_rng([seed, 832, group, boundary_index])
            source = rng.permutation(32) + group * 32
            while np.any(source == target) or (previous is not None and np.any(source == previous)):
                source = rng.permutation(32) + group * 32
            group_maps.append(source)
            previous = source
        maps.append(group_maps)
    return maps


def mix_contexts(observations, actions, seed, switches, timing):
    """Splice complete action/change segments with paired, permuted donors."""
    obs, acts = np.asarray(observations), np.asarray(actions)
    if (
        obs.ndim != 3
        or acts.ndim != 3
        or obs.shape[:2] != (acts.shape[0], acts.shape[1] + 1)
        or obs.shape[2:] != (2,)
        or acts.shape[2:] != (2,)
        or acts.shape[1] != 32
        or len(acts) % 32
    ):
        raise ValueError("expected groups of 32 two-wire episodes with 32 transitions")
    if switches not in (1, 3) or timing not in ("fixed", "varied"):
        raise ValueError("switches must be 1 or 3 and timing must be fixed or varied")
    delta = np.diff(obs, axis=1)
    mixed_actions, mixed_delta = acts.copy(), delta.copy()
    donors = donor_maps(seed, len(acts) // 32, switches)
    for group in range(len(acts) // 32):
        start = group * 32
        cuts = boundaries(seed, group, switches, timing)
        edges = (0, *cuts, 32)
        identity = np.arange(start, start + 32)
        for segment, (left, right) in enumerate(pairwise(edges)):
            source = identity if segment == 0 else donors[group][segment - 1]
            mixed_actions[start : start + 32, left:right] = acts[source, left:right]
            mixed_delta[start : start + 32, left:right] = delta[source, left:right]
    reconstructed = np.concatenate((np.zeros((len(acts), 1, 2)), np.cumsum(mixed_delta, axis=1)), axis=1)
    return reconstructed, mixed_actions


def training_data(init, condition, episodes):
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    obs, actions = samples(init, 1, episodes)
    if condition == "ordinary":
        return obs, actions
    count_text, timing = condition.split("_")
    return mix_contexts(obs, actions, init, 1 if count_text == "one" else 3, timing)


def fit_condition(init, condition, *, episodes=EPISODES, epochs=EPOCHS):
    obs, actions = training_data(init, condition, episodes)
    return fit(obs, actions, init, epochs=epochs, width=32)


def measure(init, condition, *, episodes=EPISODES, epochs=EPOCHS):
    model = fit_condition(init, condition, episodes=episodes, epochs=epochs)
    source = samples(init, 3, 32)
    before = rmse(model, *source)
    base = 21000 + (init - 140) * 4
    arrivals_base = 21100 + (init - 140) * 4
    returns = [return_life(model, method, seed, source) for method in METHODS for seed in range(base, base + 4)]
    arrivals = [
        {"seed": seed, "method": method, "visits": progression(RecurrentAgent(deepcopy(model), method, seed), seed)}
        for method in METHODS
        for seed in range(arrivals_base, arrivals_base + 4)
    ]
    return {
        "init": init,
        "condition": condition,
        "parameters": sum(w.size for w in model.weights),
        "episodes": episodes,
        "epochs": epochs,
        "before": before,
        "returns": returns,
        "arrivals": arrivals,
    }


def main(argv=None):
    parser = arguments(__doc__)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args(argv)
    if args.episodes < 32 or args.episodes % 32 or args.epochs < 1:
        parser.error("--episodes must be a positive multiple of 32 and --epochs must be positive")
    jobs = list(product(INITS, CONDITIONS))
    run(
        args,
        jobs,
        measure,
        episodes=args.episodes,
        epochs=args.epochs,
        conditions=CONDITIONS,
        methods=METHODS,
        route=ROUTE,
        arrival_count=6,
    )


if __name__ == "__main__":
    main()
