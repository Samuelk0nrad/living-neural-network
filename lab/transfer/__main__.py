"""Run the transfer pilot and keep the raw paired measurements."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from . import TICKS
from .evaluate import DECISIONS, replicate
from .train import BATCH, EPOCHS, STEPS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=4096, help="training episodes per condition and seed")
    parser.add_argument("--seeds", type=int, default=3, help="number of independent training initializations")
    parser.add_argument("--trials", type=int, default=8, help="test seeds per initialization and scenario")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True, help="JSON file outside the scratch leaderboard")
    parser.add_argument("--weights", type=Path, help="optional directory for the trained networks")
    args = parser.parse_args()
    if min(args.episodes, args.seeds, args.trials, args.jobs) < 1:
        parser.error("episodes, seeds, trials and jobs must be positive")
    if args.weights:
        args.weights.mkdir(exist_ok=True, parents=True)

    run = partial(replicate, episodes=args.episodes, trials=args.trials, weights=args.weights)
    seeds = range(args.seeds)
    if args.jobs == 1:
        runs = list(map(run, seeds))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, args.seeds)) as pool:
            runs = list(pool.map(run, seeds))
    result = {
        "protocol": 1,
        "numpy": np.__version__,
        "episodes": args.episodes,
        "training_steps": STEPS,
        "epochs": EPOCHS,
        "batch": BATCH,
        "test_decisions": DECISIONS,
        "ticks_per_decision": TICKS,
        "runs": runs,
    }
    data = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(data + "\n")
    print(f"Saved {len(runs)} initializations with {len(runs[0]['trials'])} paired trials each to {args.output}")


if __name__ == "__main__":
    main()
