"""Run the frozen round-five confirmation for remembering bodies."""

from __future__ import annotations

from copy import deepcopy
from itertools import product

from ..transfer.heldout import Trial
from .core import Agent, Temporal, prediction_error, train, transitions
from .gated import RecurrentAgent, rmse
from .gated import fit as fit_gated
from .lifetime import ROUTE, GeneratedBody, lifetime, standard_bodies
from .memory import samples
from .run import arguments, run
from .switch_training import train_switch
from .timescales import Timescales

EPISODES = 4096
INITS = range(20, 26)
LIVES = 8
MODELS = ("base", "scratch", "gated", "switch_gru")
METHODS = {
    "base": ("frozen", "online", "slow", "fast_only"),
    "scratch": ("online",),
    "gated": ("slow",),
    "switch_gru": ("slow",),
}


def bodies(seed: int, route: str):
    if route == "original":
        return standard_bodies(seed)
    if route == "cable":
        return [GeneratedBody("cable", seed), Trial("arm", seed + 100_000), Trial("raw_drone", seed + 200_000)]
    raise ValueError(f"Unknown route: {route}")


def confirm(init: int, model_name: str):
    if model_name not in MODELS:
        raise ValueError(f"Unknown model: {model_name}")
    source_samples = samples(init, 3, 32)
    if model_name in ("base", "scratch"):
        source = transitions(*source_samples, 8)
        model = Temporal(init, 8, 96)
        if model_name == "base":
            training = samples(init, 1, EPISODES)
            train(model, [transitions(*training, model.history)], init)
        make = Agent

        def error(net):
            return prediction_error(net, source)
    else:
        if model_name == "gated":
            model = fit_gated(*samples(init, 1, EPISODES), init, width=32)
        else:
            model = train_switch(init, EPISODES)
        make = RecurrentAgent

        def error(net):
            return rmse(net, *source_samples)

    before = error(model)
    lives = []
    for route, offset in (("original", 8000), ("cable", 8100)):
        for seed in range(offset + (init - 20) * LIVES, offset + (init - 19) * LIVES):
            for method in METHODS[model_name]:
                options = {"update": Timescales} if model_name == "base" and method == "fast_only" else {}
                agent = make(deepcopy(model), method, seed, **options)
                rows = lifetime(agent, seed, bodies(seed, route))
                lives.append(
                    {"seed": seed, "method": method, "visits": rows, "after": error(agent.model), "route": route}
                )
    return {
        "model": model_name,
        "init": init,
        "parameters": sum(weight.size for weight in model.weights),
        "before": before,
        "lives": lives,
    }


def main(argv=None):
    parser = arguments(__doc__)
    args = parser.parse_args(argv)
    jobs = list(product(INITS, MODELS))
    run(args, jobs, confirm, study="remembering_bodies", episodes=EPISODES, lives=LIVES, route=ROUTE)


if __name__ == "__main__":
    main()
