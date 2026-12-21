"""Separate changes to training horizon, planning horizon and strength of the temporary fit."""

from itertools import product

from . import forecast_training, screen
from .context import ContextAgent
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run

# Horizon, geometric discount and training-time ridge penalty.
TRAINING = (
    (1, 1.0, 1.0),
    (2, 1.0, 1.0),
    (4, 1.0, 0.01),
    (4, 0.5, 0.01),
    (4, 1.0, 1.0),
    (8, 1.0, 0.01),
    (8, 0.5, 0.01),
    (2, 0.5, 0.01),
    (2, 1.0, 0.1),
    (1, 1.0, 0.1),
    (4, 0.5, 0.1),
    (4, 1.0, 0.1),
)
PLANNING = (1, 2, 3, 4, 6)
SOURCES = ("centered", "path")
PENALTIES = (1.0, 0.01, 0.1)


def measure(net, init, source, horizon, penalty, updates):
    net.penalty = penalty
    trials = []
    for name, seed in product(screen.BODIES, screen.seeds(init)):
        body = screen.body(name, seed)
        draws = schedule(seed, 0, body.motors, STEPS, grid=False)
        agent = ContextAgent(net, "frozen", seed)
        result, _ = visit_body(agent, body, draws, horizon=horizon, reward=True, last_reward=0)
        trials.append({"body": name, "seed": seed, **result})
    return {
        "init": init,
        "source": source,
        "horizon": horizon,
        "penalty": penalty,
        "updates": updates,
        "trials": trials,
    }


def training(init, horizon, discount, penalty):
    net, steps = forecast_training.fit(init, horizon=horizon, discount=discount, penalty=penalty)
    source = f"forecast{horizon}d{discount}train{penalty}"
    return [measure(net, init, source, 2, p, steps) for p in PENALTIES]


def planning(init, source):
    net, steps = screen.fit(init, source)
    return [measure(net, init, source, h, p, steps) for h, p in product(PLANNING, PENALTIES[:2])]


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--planning", action="store_true", help="Vary the live horizon, keeping training fixed")
    args = parser.parse_args()
    if args.planning:
        run(
            args, list(product(screen.INITS, SOURCES)), planning, flatten=True, bodies=screen.BODIES, lives=screen.LIVES
        )
    else:
        jobs = [(i, *case) for i, case in product(screen.INITS, TRAINING)]
        run(args, jobs, training, flatten=True, bodies=screen.BODIES, lives=screen.LIVES)
