"""Mix measured-history and four-step objectives without changing the model or training budget."""

from statistics import fmean

import numpy as np

from . import multistep
from .core import train
from .data import datasets
from .paired import unique
from .ports import PortPredictor
from .run import arguments, run

INITS = range(160, 166)
CASES = ("teacher", "path", "mixed", "curriculum")


def schedules(seed, epochs, batches):
    """True selects the path loss. Rank batch positions independently of the data shuffle."""
    if epochs <= 0 or epochs % 2 or batches <= 0 or batches % 4:
        raise ValueError("Need an even number of passes and a multiple of four batches per pass")
    rng = np.random.default_rng([seed, 843])
    ranks = np.stack([rng.permutation(batches) for _ in range(epochs)])
    quotas = np.repeat([batches // 4, 3 * batches // 4], epochs // 2)
    return {
        "teacher": np.zeros_like(ranks, dtype=bool),
        "path": np.ones_like(ranks, dtype=bool),
        "mixed": ranks < batches // 2,
        "curriculum": ranks < quotas[:, None],
    }


class ScheduledLoss:
    """Select exactly one original loss per update, sharing all weights and Adam state."""

    def __init__(self, model, schedule):
        self.weights = model.weights
        self.teacher = multistep.BlockLoss(model, "teacher")
        self.path = multistep.BlockLoss(model, "path")
        self.schedule = iter(schedule.flat)

    def loss_and_gradients(self, past, actions, delta):
        objective = self.path if next(self.schedule) else self.teacher
        return objective.loss_and_gradients(past, actions, delta)


def fit(seed, *, episodes=multistep.EPISODES, epochs=multistep.EPOCHS):
    def prepare(observations, commands, rewards, history):
        return multistep.blocks(observations, commands, multistep.DEPTH, history=history)

    data = datasets(seed, episodes, history=multistep.HISTORY, prepare=prepare)
    batches, extra = divmod(len(data[0][0]), multistep.BATCH)
    if extra:
        raise ValueError("A partial batch would change the number of examples assigned to each loss")
    models = {}
    for case, schedule in schedules(seed, epochs, batches).items():
        model = PortPredictor(seed, history=multistep.HISTORY, width=multistep.WIDTH)
        objective = ScheduledLoss(model, schedule)
        steps = train(objective, data, seed, epochs=epochs, batch=multistep.BATCH)
        if steps != schedule.size:
            raise RuntimeError("Training did not follow the full schedule")
        models[case] = model, steps
    return models


def measure(init, *, episodes=multistep.EPISODES, epochs=multistep.EPOCHS, lives=multistep.LIVES):
    models = fit(init, episodes=episodes, epochs=epochs)
    first = 23000 + (init - INITS.start) * multistep.LIVES
    return multistep.evaluate(init, models, first, episodes=episodes, lives=lives)


def selection(raw):
    """Apply the predeclared two-arm rule to a complete development panel."""
    arms = ("arm", "delayed_arm")
    runs = unique((r["init"], r["cases"]) for r in raw["runs"])
    if set(runs) != set(INITS):
        raise ValueError("Expected the six development training seeds")
    scores = {}
    for case in CASES:
        rewards = {body: [] for body in arms}
        for init, cases in runs.items():
            first = 23000 + (init - INITS.start) * multistep.LIVES
            for body in arms:
                trials = unique((t["seed"], t["mean"]) for t in cases[case]["trials"] if t["body"] == body)
                if set(trials) != set(range(first, first + multistep.LIVES)):
                    raise ValueError(f"Incomplete or unpaired trials for {case} on {body}")
                rewards[body].append(fmean(trials.values()))
        scores[case] = {body: fmean(rewards[body]) for body in arms}
    anchors = ("teacher", "path")
    best = {body: max(scores[k][body] for k in anchors) for body in arms}
    for row in scores.values():
        row["mean"] = fmean(row[body] for body in arms)
        row["shortfall"] = max(best[body] - row[body] for body in arms)
    eligible = [
        k
        for k in ("mixed", "curriculum")
        if all(
            scores[k]["shortfall"] < scores[a]["shortfall"] and scores[k]["mean"] > scores[a]["mean"]
            for a in anchors
        )
    ]
    selected = min(eligible, key=lambda k: (scores[k]["shortfall"], -scores[k]["mean"]), default=None)
    return {"selected": selected, "cases": scores}


def relative_error(panels, horizon):
    """Squared drift relative to no movement, pooling equal counts of forecast starts."""
    cells = [panel[str(horizon)] for panel in panels]
    return sum(c["error"] ** 2 for c in cells) / sum(c["still"] ** 2 for c in cells)


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        [(i,) for i in INITS],
        measure,
        episodes=multistep.EPISODES,
        epochs=multistep.EPOCHS,
        batch_blocks=multistep.BATCH,
        depth=multistep.DEPTH,
        horizons=multistep.HORIZONS,
        grid_times=list(multistep.GRID_TIMES),
        families=multistep.FAMILIES,
        cases=CASES,
    )
