"""Probe switch timescales and recurrent state carry in the shared GRU."""

from __future__ import annotations

from copy import deepcopy
from itertools import product

import numpy as np

from .gated import RecurrentAgent, fit, rmse
from .lifetime import EARLY, ROUTE, schedule, standard_bodies, visit_body
from .memory import samples
from .progression import progression
from .run import arguments, run
from .switch_training import mix_suffixes

INITS = range(80, 86)
EPISODES = 4096
EPOCHS = 6
TIMESCALES = ("ordinary", "single", "multiple")
METHODS = ("frozen", "slow")
DIAGNOSTIC_STEPS = 50


def mix_blocks(observations, actions, seed: int):
    """Permute intact 8-step action/change blocks within groups of 32 episodes."""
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
    delta = np.diff(obs, axis=1)
    mixed_actions, mixed_delta = acts.copy(), delta.copy()
    rng = np.random.default_rng([seed, 81])
    for start in range(0, len(acts), 32):
        previous = None
        for left in range(0, 32, 8):
            source = rng.permutation(32) + start
            # Every row changes donor at each boundary; no donor is itself.
            while np.any(source == np.arange(start, start + 32)) or (
                previous is not None and np.any(source == previous)
            ):
                source = rng.permutation(32) + start
            mixed_actions[start : start + 32, left : left + 8] = acts[source, left : left + 8]
            mixed_delta[start : start + 32, left : left + 8] = delta[source, left : left + 8]
            previous = source
    reconstructed = np.concatenate((np.zeros((len(acts), 1, 2)), np.cumsum(mixed_delta, axis=1)), axis=1)
    return reconstructed, mixed_actions


def training_data(init, timescale, episodes):
    obs, actions = samples(init, 1, episodes)
    if timescale == "ordinary":
        return obs, actions
    if timescale == "single":
        return mix_suffixes(obs, actions, init)
    if timescale == "multiple":
        return mix_blocks(obs, actions, init)
    raise ValueError(f"unknown timescale condition: {timescale}")


def fit_condition(init, timescale, *, episodes=EPISODES, epochs=EPOCHS):
    obs, actions = training_data(init, timescale, episodes)
    return fit(obs, actions, init, epochs=epochs, width=32)


def _state_probe(agent, body, draws, *, horizon, reset_hidden):
    """Fork a 50-step rollout with fixed weights and either carried or zero state."""
    probe = deepcopy(agent)
    body = deepcopy(body)
    if reset_hidden:
        probe.hidden[:] = 0
    before = body.observation.copy()
    scores = []
    for random, command, candidates in draws:
        if not random:
            command = probe.choose(before, candidates, horizon=horizon)
        change = body.step(command)
        observed_delta = body.observation - before
        probe.hidden = probe.model.update_state(probe.hidden, np.asarray(command)[None, :], observed_delta[None, :])
        scores.append(change)
        before = body.observation.copy()
    return float(np.mean(scores[:EARLY]))


def return_life(model, method, seed, source):
    """Run normal lifetime plus an isolated reset-state probe at each return."""
    agent = RecurrentAgent(deepcopy(model), method, seed)
    bodies = standard_bodies(seed)
    paused = {}
    rewards = [0.0] * len(bodies)
    rows, probes = [], []
    for visit, idx in enumerate(ROUTE):
        body = bodies[idx]
        draws = schedule(seed, visit, 2, 200, grid=True)
        options = {"horizon": 2, "reward": False, "last_reward": rewards[idx]}
        if idx in paused:
            reference, _ = visit_body(paused.pop(idx), deepcopy(body), draws[:EARLY], **options)
            carry_early = _state_probe(agent, body, draws[:DIAGNOSTIC_STEPS], horizon=2, reset_hidden=False)
            reset_early = _state_probe(agent, body, draws[:DIAGNOSTIC_STEPS], horizon=2, reset_hidden=True)
        else:
            reference = None
            carry_early = reset_early = None
        result, rewards[idx] = visit_body(agent, body, draws, **options)
        rows.append({"body": idx, **result, "no_gap": None if reference is None else reference["early"]})
        probes.append(
            {
                "body": idx,
                "carry_frozen_early": carry_early,
                "reset_frozen_early": reset_early,
                "carried_state_effect": None if carry_early is None else carry_early - reset_early,
            }
        )
        if idx in ROUTE[visit + 1 :]:
            paused[idx] = deepcopy(agent)
    return {"seed": seed, "method": method, "visits": rows, "state_probe": probes, "after": rmse(agent.model, *source)}


def measure(init, timescale, *, episodes=EPISODES, epochs=EPOCHS):
    model = fit_condition(init, timescale, episodes=episodes, epochs=epochs)
    source = samples(init, 3, 32)
    before = rmse(model, *source)
    returns = [
        return_life(model, method, seed, source)
        for method in METHODS
        for seed in range(15000 + (init - 80) * 4, 15004 + (init - 80) * 4)
    ]
    arrivals = [
        {"seed": seed, "method": method, "visits": progression(RecurrentAgent(deepcopy(model), method, seed), seed)}
        for method in METHODS
        for seed in range(15100 + (init - 80) * 4, 15104 + (init - 80) * 4)
    ]
    return {
        "init": init,
        "timescale": timescale,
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
    jobs = list(product(INITS, TIMESCALES))
    run(
        args,
        jobs,
        measure,
        episodes=args.episodes,
        epochs=args.epochs,
        timescales=TIMESCALES,
        methods=METHODS,
        route=ROUTE,
        arrival_count=6,
    )


if __name__ == "__main__":
    main()
