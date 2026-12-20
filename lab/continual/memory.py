"""Compare lifetime learning rules on the same initial networks and body schedules."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from itertools import product

import numpy as np

from ..transfer.generate import generate
from .core import Agent, Temporal, prediction_error, train, transitions
from .lifetime import ROUTE, lifetime, standard_bodies
from .plasticity import METHODS
from .run import arguments, run

# H16 at width 53 has 3,769 parameters. H8 at width 96 has 3,750.
SCREENS = {
    "rules": ("base", "long", "matched", "scratch"),
    "rates": ("rates",),
    "retention": ("retention",),
    "recurrent": ("recurrent",),
    "gated": ("gated",),
}
SHAPES = {"base": (8, 96), "long": (16, 96), "matched": (16, 53)}


def samples(seed, stream, episodes):
    return generate(np.random.default_rng([seed, stream]), episodes, 32, vary_delay=True)


def screen(setting, seed, episodes, lives):
    source = samples(seed, 3, 32)
    training = samples(seed, 1, episodes)
    methods = ["frozen", "online", "slow"]
    if setting in ("recurrent", "gated"):
        from .recurrent import RecurrentAgent

        if setting == "gated":
            from .gated import fit, rmse
        else:
            from .recurrent import fit, rmse

        model = fit(*training, seed)
        make = RecurrentAgent

        def error(net):
            return rmse(net, *source)
    else:
        history, width = SHAPES.get(setting, (8, 96))
        model = Temporal(seed, history, width)
        make = Agent
        if setting != "scratch":
            experience = transitions(*training, history)
            train(model, [experience], seed)
        panel = transitions(*source, history)
        if setting == "scratch":
            methods = ["online", "slow"]
        if setting == "base":
            methods = list(METHODS)
        if setting == "rates":
            from .meta import META_METHODS, MetaPlasticity

            methods = list(META_METHODS)
            make = partial(Agent, update=MetaPlasticity)
        if setting == "retention":
            from .retention import RETENTION_METHODS, Retention

            methods = list(RETENTION_METHODS)
            size = len(experience[0])
            rows = np.random.default_rng([seed, 9]).choice(size, min(256, size), replace=False)
            source_rows = tuple(x[rows] for x in experience)
            make = partial(Agent, update=partial(Retention, source=source_rows))

        def error(net):
            return prediction_error(net, panel)

    initial = error(model)
    results = []
    for test_seed in range(3000 + seed * lives, 3000 + (seed + 1) * lives):
        for method in methods:
            agent = make(deepcopy(model), method, test_seed)
            rows = lifetime(agent, test_seed, standard_bodies(test_seed))
            record = {"seed": test_seed, "method": method, "visits": rows, "after": error(agent.model)}
            if setting == "rates":
                record["end_rate"] = float(agent.learning.rate * agent.learning.last_gate)
            results.append(record)
    return {
        "model": setting,
        "init": seed,
        "parameters": sum(w.size for w in model.weights),
        "before": initial,
        "lives": results,
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--screen", choices=SCREENS, default="rules")
    parser.add_argument("--episodes", type=int, default=4096)
    parser.add_argument("--lives", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    if min(args.episodes, args.lives, args.seeds) < 1:
        parser.error("budgets must be positive")
    jobs = list(product(SCREENS[args.screen], range(args.seeds), [args.episodes], [args.lives]))
    run(args, jobs, screen, screen=args.screen, episodes=args.episodes, route=ROUTE)
