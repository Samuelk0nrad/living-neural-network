"""Can learned weighting make a temporary reward fit robust to extra readings?"""

from itertools import product

from .channels import LAYOUTS, trial
from .context import ContextPredictor, examples
from .core import train
from .data import SHAPES, datasets
from .goals import shifted_examples
from .run import arguments, run
from .worlds import FAMILIES


def measure(init, weighted):
    model = ContextPredictor(init, weighted=weighted)
    data = datasets(init, 4096, shapes=SHAPES, prepare=shifted_examples(examples, init))
    updates = train(model, data, init, epochs=8)
    first = 11000 + (init - 40) * 4
    return {
        "init": init,
        "weighted": weighted,
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "trials": [
            trial(model, True, name, seed, *shape)
            for name, seed, shape in product(FAMILIES, range(first, first + 4), LAYOUTS)
        ],
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    jobs = list(product(range(40, 46), (False, True)))
    run(args, jobs, measure, families=FAMILIES, layouts=LAYOUTS, episodes=4096, epochs=8)
