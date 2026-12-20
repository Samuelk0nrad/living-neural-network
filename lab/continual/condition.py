"""Cross temporary reward memory with the diversity of the pretraining objective."""

from copy import deepcopy
from itertools import product

from . import context, value
from .core import train
from .data import SHAPES, datasets
from .goals import shifted_examples, trials
from .run import arguments, run


def fit(init, *, temporary, varied, episodes=4096, epochs=8):
    module = context if temporary else value
    model = context.ContextPredictor(init) if temporary else value.ValuePredictor(init)
    prepare = shifted_examples(module.examples, init) if varied else module.examples
    data = datasets(init, episodes, shapes=SHAPES, prepare=prepare)
    steps = train(model, data, init, epochs=epochs)
    return model, steps


def measure(init, temporary, varied):
    model, steps = fit(init, temporary=temporary, varied=varied)
    cls = context.ContextAgent if temporary else value.ValueAgent
    records = []
    for seed, method in product(range(6000 + init * 4, 6004 + init * 4), ("frozen", "slow")):

        def make(method=method, seed=seed):
            return cls(deepcopy(model), method, seed)

        records.extend({"method": method, **row} for row in trials(make, seed))
    return {
        "init": init,
        "temporary": temporary,
        "varied": varied,
        "parameters": sum(w.size for w in model.weights),
        "updates": steps,
        "trials": records,
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    jobs = list(product(range(3), (False, True), (False, True)))
    run(args, jobs, measure, episodes=4096, shapes=SHAPES)
