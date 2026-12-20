"""Compare two ways of learning the task from absolute readings on the original trials."""

from copy import deepcopy
from itertools import product

from .core import train
from .data import SHAPES, datasets
from .generalize import LAYOUTS, PUBLIC, make_body
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run
from .value import ValueAgent, ValuePredictor, examples


def measure(init, motion, episodes, lives):
    model = ValuePredictor(init, motion=motion)
    data = datasets(init, episodes, shapes=SHAPES, prepare=examples)
    steps = train(model, data, init, epochs=8)
    trials = []
    seeds = range(6000 + init * lives, 6000 + (init + 1) * lives)
    for name, seed in product((*LAYOUTS, *PUBLIC), seeds):
        body = make_body(name, seed)
        draws = schedule(seed, 0, body.motors, STEPS, grid=False)
        row = {"name": name, "seed": seed}
        for method in ("slow", "frozen"):
            policy = ValueAgent(deepcopy(model), method, seed)
            row[method], _ = visit_body(policy, deepcopy(body), draws, horizon=2, reward=True, last_reward=0)
        trials.append(row)
    return {
        "init": init,
        "motion": motion,
        "updates": steps,
        "parameters": sum(w.size for w in model.weights),
        "trials": trials,
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    args = parser.parse_args()
    jobs = list(product(range(3), (False, True), (4096,), (4,)))
    run(args, jobs, measure, episodes=4096, shapes=SHAPES)
