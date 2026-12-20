"""Does training through cumulative motion improve delay sensitivity and frozen control?"""

import numpy as np

from ..transfer import TICKS
from ..transfer.generate import TRAIN_DELAYS, generate
from ..transfer.heldout import Trial
from ..transfer.train import STEPS
from . import lifetime
from .core import Agent, train
from .delay_check import (
    ARMS,
    EPISODES,
    EPOCHS,
    HISTORY,
    LENGTHS,
    PROBES,
    TRIALS,
    WIDTH,
    collect,
    score,
)
from .mixed_horizon import ScheduledLoss, schedules
from .multistep import BATCH, DEPTH, blocks
from .ports import PortPredictor
from .run import arguments, run

INITS = range(220, 226)
CASES = ("teacher", "mixed", "path")
HORIZON = 2


def fit(seed, *, episodes=EPISODES, epochs=EPOCHS):
    rng = np.random.default_rng([seed, 1])
    observations, commands = generate(rng, episodes, STEPS, randomized=True, vary_delay=True)
    data = blocks(observations, commands, DEPTH, history=HISTORY)
    batches, extra = divmod(len(data[0]), BATCH)
    if extra:
        raise ValueError("A partial batch would change the number of examples assigned to each loss")
    plans = schedules(seed, epochs, batches)
    models = {}
    for case in CASES:
        model = PortPredictor(seed, history=HISTORY, width=WIDTH)
        objective = ScheduledLoss(model, plans[case])
        steps = train(objective, [data], seed, epochs=epochs, batch=BATCH)
        if steps != plans[case].size:
            raise RuntimeError("Training did not follow the full schedule")
        models[case] = model, steps
    return models


def control(model, seed, draws):
    """Restart from the same pose and empty history on each side of the timing intervention."""
    rows = {}
    for name in ARMS:
        rows[name], _ = lifetime.visit_body(
            Agent(model, "frozen", seed),
            Trial(name, seed),
            draws,
            horizon=HORIZON,
            reward=False,
            last_reward=0,
        )
    return rows


def evaluate(init, models, first, *, episodes=EPISODES, trials=TRIALS, probes=PROBES):
    cases = {
        case: {
            "parameters": sum(w.size for w in model.weights),
            "updates": steps,
            "physical": episodes * STEPS,
            "trials": [],
        }
        for case, (model, steps) in models.items()
    }
    for seed in range(first, first + trials):
        primary = collect(seed, probes)
        matched = collect(seed, probes, matched=True)
        draws = lifetime.schedule(seed, 0, 2, lifetime.STEPS, grid=True)
        for case, (model, _) in models.items():
            row = {
                "seed": seed,
                **score(model, *primary),
                "matched": score(model, *matched),
                "control": control(model, seed, draws),
            }
            cases[case]["trials"].append(row)
    return {"init": init, "cases": cases}


def measure(init, *, episodes=EPISODES, epochs=EPOCHS, trials=TRIALS, probes=PROBES):
    models = fit(init, episodes=episodes, epochs=epochs)
    first = 29000 + (init - INITS.start) * TRIALS
    return evaluate(init, models, first, episodes=episodes, trials=trials, probes=probes)


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        [(i,) for i in INITS],
        measure,
        episodes=EPISODES,
        steps=STEPS,
        epochs=EPOCHS,
        batch=BATCH * DEPTH,
        batch_blocks=BATCH,
        depth=DEPTH,
        cases=CASES,
        training_delays_ticks=TRAIN_DELAYS,
        test_delay_ticks=TICKS,
        histories=LENGTHS,
        probes_per_panel=PROBES,
        trials_per_init=TRIALS,
        control_steps=lifetime.STEPS,
        control_horizon=HORIZON,
    )
