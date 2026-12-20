"""Run the round-five additional temporal controls and arrival progression study."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from itertools import product

from .calibration import Calibrated, fit_rates
from .core import Agent, Temporal, prediction_error, train, transitions
from .gated import RecurrentAgent
from .gated import fit as fit_gated
from .lifetime import ROUTE, lifetime, standard_bodies
from .memory import samples
from .progression import progression
from .run import arguments, run
from .timescales import Timescales

EXTRA_METHODS = ("fast_only", "consolidation", "learned_scalar", "learned_tensor")
PROGRESSION_METHODS = ("online", "slow", "frozen", "gru_slow", *EXTRA_METHODS)


def _trained(init, episodes):
    training = samples(init, 1, episodes)
    model = Temporal(init, 8, 96)
    train(model, [transitions(*training, model.history)], init)
    return model, training


def extra(init, episodes=4096):
    """One pretraining initialization and four paired lives per temporal method."""
    model, training = _trained(init, episodes)
    source = transitions(*samples(init, 3, 32), model.history)
    before = prediction_error(model, source)
    scalar = fit_rates(model, training, init + 40, per_tensor=False)
    tensor = fit_rates(model, training, init + 40, per_tensor=True)
    rows = []
    for seed in range(3000 + init * 4, 3004 + init * 4):
        for method in EXTRA_METHODS:
            if method in ("fast_only", "consolidation"):
                make = partial(Agent, update=Timescales)
                agent = make(deepcopy(model), method, seed)
            else:
                rates = scalar if method == "learned_scalar" else tensor
                make = partial(Agent, update=partial(Calibrated, rates=rates))
                agent = make(deepcopy(model), method, seed)
            visits = lifetime(agent, seed, standard_bodies(seed))
            record = {"seed": seed, "method": method, "visits": visits, "after": prediction_error(agent.model, source)}
            if method == "learned_scalar":
                record["rates"] = [float(scalar[0])]
            elif method == "learned_tensor":
                record["rates"] = [float(value) for value in tensor]
            rows.append(record)
    return {
        "model": "base",
        "init": init,
        "parameters": sum(weight.size for weight in model.weights),
        "before": before,
        "lives": rows,
    }


def progression_runs(init, episodes=4096):
    """Train once, then evaluate all eight arrival methods on matched seed ranges."""
    model, training = _trained(init, episodes)
    scalar = fit_rates(model, training, init + 40, per_tensor=False)
    tensor = fit_rates(model, training, init + 40, per_tensor=True)
    gated = fit_gated(*training, init, width=32)
    results = []
    for method in PROGRESSION_METHODS:
        if method == "gru_slow":
            agent_factory = lambda seed: RecurrentAgent(deepcopy(gated), "slow", seed)
            source, label = gated, "gated"
        elif method in ("fast_only", "consolidation"):
            agent_factory = lambda seed, method=method: Agent(deepcopy(model), method, seed, update=Timescales)
            source, label = model, "base"
        elif method in ("learned_scalar", "learned_tensor"):
            rates = scalar if method == "learned_scalar" else tensor
            agent_factory = lambda seed, method=method, rates=rates: Agent(
                deepcopy(model), method, seed, update=partial(Calibrated, rates=rates)
            )
            source, label = model, "base"
        else:
            agent_factory = lambda seed, method=method: Agent(deepcopy(model), method, seed)
            source, label = model, "base"
        lives = [
            {"seed": seed, "method": method, "visits": progression(agent_factory(seed), seed)}
            for seed in range(7000 + (init - 10) * 8, 7008 + (init - 10) * 8)
        ]
        record = {
            "init": init,
            "model": label,
            "parameters": sum(weight.size for weight in source.weights),
            "lives": lives,
        }
        if method == "learned_scalar":
            record["rates"] = [float(scalar[0])]
        elif method == "learned_tensor":
            record["rates"] = [float(value) for value in tensor]
        results.append(record)
    return results


def main(argv=None):
    parser = arguments(__doc__)
    parser.add_argument("--study", choices=("extra", "progression"), required=True)
    parser.add_argument("--episodes", type=int, default=4096)
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.study == "extra":
        jobs = list(product(range(3), [args.episodes]))
        run(args, jobs, extra, study=args.study, episodes=args.episodes, route=ROUTE)
    else:
        jobs = list(product(range(10, 16), [args.episodes]))
        run(args, jobs, progression_runs, flatten=True, study=args.study, episodes=args.episodes)


if __name__ == "__main__":
    main()
