"""Rank a fixed proposal menu by the agreement of independent motion models."""

from copy import copy
from itertools import product
from pathlib import Path

import numpy as np

from . import demo, screen, selection
from .context import ContextAgent
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run

RISKS = (None, 0.0, 0.5, 1.0, 2.0)  # None selects one model, indexed by the development block.
FOLLOW_UP = (("zero", 0.25), *(("regret", k) for k in (0.25, 0.5, 1.0, 2.0)))
CACHE = screen.ROOT / "delayed"


def paired_scores(values, risk, criterion="zero"):
    """Penalize dispersion of gains over zero or over the hardest alternative in the menu."""
    if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
        raise ValueError("Expected finite values for each member and proposal")
    if not np.isfinite(risk) or risk < 0:
        raise ValueError("Expected a finite nonnegative disagreement penalty")
    if criterion == "zero":
        gains = values - values[:, :1]
        return gains.mean(axis=0) - risk * gains.std(axis=0)
    if criterion == "regret":
        # Candidate i versus each rival j, paired inside each model. Including
        # i == j gives zero regret to a candidate that confidently beats all rivals.
        gains = values[:, :, None] - values[:, None, :]
        return (gains.mean(axis=0) - risk * gains.std(axis=0)).min(axis=1)
    raise ValueError("Unknown reference for paired comparison")


class EnsembleAgent(ContextAgent):
    """All frozen models observe exactly one shared history of real transitions."""

    def __init__(self, models, seed, *, risk, criterion="zero"):
        if not models or len({model.history for model in models}) != 1:
            raise ValueError("Provide models with one common history length")
        if not np.isfinite(risk) or risk < 0:
            raise ValueError("Expected a finite nonnegative disagreement penalty")
        if criterion not in ("zero", "regret"):
            raise ValueError("Unknown reference for paired comparison")
        self.models = tuple(copy(model) for model in models)
        for model in self.models:
            model.gains = None
        super().__init__(self.models[0], "frozen", seed)
        self.risk, self.criterion = risk, criterion
        self.plans = self.zero = self.changed = 0

    def choose(self, observation, candidates, *, horizon, reward=True):
        if not reward or candidates.ndim != 2 or not len(candidates) or np.any(candidates[0] != 0):
            raise ValueError("Expected reward-based proposals with zero in the first row")
        values = []
        for model in self.models:
            view = copy(self)
            view.model = model
            values.append(view.forecasts(observation, candidates, horizon=horizon).mean(axis=1))
        values = np.asarray(values)
        mean_choice = int(values.mean(axis=0).argmax())
        choice = int(paired_scores(values, self.risk, self.criterion).argmax()) if self.risk else mean_choice
        self.plans += 1
        self.changed += int(choice != mean_choice)
        self.zero += int(choice == 0)
        return candidates[choice].copy()


def commands(seed, motors, explore):
    """Keep the original candidate menus, even when suppressing random actions."""
    draws = schedule(seed, 0, motors, STEPS, grid=False)
    if explore is True:
        return draws
    if explore is not False and explore != "eight":
        raise ValueError("Choose True, False or 'eight' for exploration")
    prefix = 8 if explore == "eight" else 0
    return [(t < prefix, command, proposals) for t, (_, command, proposals) in enumerate(draws)]


def visit(models, body, seed, *, risk=0.0, explore=True, criterion="zero"):
    """Run a frozen life with standard exploration, no random commands or only the initial eight."""
    draws = commands(seed, body.motors, explore)
    agent = EnsembleAgent(models, seed, risk=risk, criterion=criterion)
    scores, _ = visit_body(agent, body, draws, horizon=2, reward=True, last_reward=0)
    return {**scores, "plans": agent.plans, "zero": agent.zero, "changed": agent.changed}


def load_models(cache=CACHE):
    return tuple(
        selection.configure(demo.load(Path(cache) / f"2-zero-1.0-{init}.npz", centered=True), "p0.001")
        for init in screen.INITS
    )


def measure(init, risk, explore, cache=CACHE, criterion="zero", single_init=None):
    seeds = screen.seeds(init)
    if single_init is not None and (risk is not None or single_init not in screen.INITS):
        raise ValueError("A fixed single fit must be a development model without an ensemble penalty")
    models = load_models(cache)
    if risk is None:
        models = (models[screen.INITS.index(init if single_init is None else single_init)],)
    trials = [
        {
            "body": name,
            "seed": seed,
            **visit(models, screen.body(name, seed), seed, risk=risk or 0.0, explore=explore, criterion=criterion),
        }
        for name, seed in product(screen.BODIES, seeds)
    ]
    result = {
        "init": init,
        "risk": risk,
        "explore": explore,
        "members": len(models),
        "criterion": criterion,
        "parameters": sum(w.size for model in models for w in model.weights),
        "trials": trials,
    }
    if single_init is not None:
        result["single_init"] = single_init
    return result


def summarize(runs):
    """Pool visits for each variant, preserving the body and development block breakdowns."""
    groups = {}
    for row in runs:
        key = row["explore"], row["criterion"], row["risk"], row.get("single_init")
        groups.setdefault(key, []).extend(row["trials"])

    def summary(trials):
        plans = sum(t["plans"] for t in trials)
        return {
            "n": len(trials),
            "mean": float(np.mean([t["mean"] for t in trials])),
            "crashes": sum(t["crashes"] for t in trials),
            "plans": plans,
            "zero_rate": sum(t["zero"] for t in trials) / plans,
            "changed_rate": sum(t["changed"] for t in trials) / plans,
            "always_zero": sum(t["zero"] == t["plans"] for t in trials),
        }

    for (explore, criterion, risk, single_init), trials in groups.items():
        if len({(t["body"], t["seed"]) for t in trials}) != len(trials):
            raise ValueError("Duplicate visit in a single variant")
        yield {
            "explore": explore,
            "criterion": criterion,
            "risk": risk,
            "single_init": single_init,
            **summary(trials),
            "bodies": {
                name: summary([t for t in trials if t["body"] == name])
                for name in dict.fromkeys(t["body"] for t in trials)
            },
            "blocks": {
                init: summary(group)
                for init in screen.INITS
                if (group := [t for t in trials if t["seed"] in screen.seeds(init)])
            },
        }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--from-cache", type=Path, default=CACHE)
    parser.add_argument("--follow-up", action="store_true", help="Compare against every alternative in the menu")
    parser.add_argument("--initial-only", action="store_true", help="Keep only the first eight random actions")
    parser.add_argument(
        "--singles", action="store_true", help="Cross each single model with all blocks, no exploration"
    )
    args = parser.parse_args()
    if args.singles and (args.initial_only or args.follow_up):
        parser.error("--singles is an independent control")
    cases = FOLLOW_UP if args.follow_up else [("zero", k) for k in RISKS]
    schedules = ("eight",) if args.initial_only else (True, False)
    jobs = [(i, k, e, args.from_cache, c) for i, e, (c, k) in product(screen.INITS, schedules, cases)]
    if args.singles:
        cases = [("zero", None)]
        jobs = [(i, None, False, args.from_cache, "zero", fixed) for i, fixed in product(screen.INITS, repeat=2)]
    run(args, jobs, measure, bodies=screen.BODIES, inits=screen.INITS, cases=cases, lives=screen.LIVES)
