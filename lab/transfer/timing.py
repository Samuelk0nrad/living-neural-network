"""Cross training delays and planning horizon on fresh test seeds after the pilot."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from .evaluate import control, exploration, retention
from .generate import TRAIN_DELAYS, generate
from .heldout import SCENARIOS
from .model import Learner, examples
from .train import STEPS, pretrain

EPISODES = 4096
TRIALS = 8


def replicate(seed):
    models = {mode: pretrain(seed, EPISODES, vary_delay=mode == "varied") for mode in ("immediate", "varied")}
    source = examples(*generate(np.random.default_rng([seed, 3]), 32, STEPS))
    before = {mode: retention(model, source) for mode, model in models.items()}
    start = 2000 + seed * TRIALS
    trials = []
    for name, test_seed in product(SCENARIOS, range(start, start + TRIALS)):
        commands, explore = exploration(test_seed)
        conditions = {}
        for mode, horizon, frozen in product(models, (1, 2), (False, True)):
            agent = Learner(deepcopy(models[mode]), frozen=frozen, horizon=horizon)
            scores = control(name, test_seed, commands, explore, agent)
            scores["source_before"] = before[mode]
            scores["source_after"] = retention(agent.model, source)
            key = f"{mode}_{horizon}_{'frozen' if frozen else 'online'}"
            conditions[key] = scores
        trials.append({"scenario": name, "seed": test_seed, "conditions": conditions})
    return {"initialization": seed, "trials": trials}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs = list(pool.map(replicate, range(3)))
    data = {"numpy": np.__version__, "episodes": EPISODES, "training_delays_ticks": TRAIN_DELAYS, "runs": runs}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
