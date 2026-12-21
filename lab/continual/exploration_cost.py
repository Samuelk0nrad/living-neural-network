"""Post hoc replay of the locked transfer policy under three exploration schedules."""

import json
from copy import copy
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from . import demo, screen, selection, transfer_results
from . import transfer_check as locked
from .context import ContextAgent
from .generalize import Baseline
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run

CONFIRMATION = transfer_results.SOURCE
PREFIX = 8
CASES = {
    "transfer": ("scheduled", True),
    "scheduled_zero": ("scheduled", False),
    "eight_plan": ("eight", True),
    "eight_zero": ("eight", False),
    "none_plan": ("none", True),
    "neutral": ("none", False),
}
CONTRASTS = (
    ("transfer", "neutral"),
    ("transfer", "scheduled_zero"),
    ("eight_plan", "eight_zero"),
    ("none_plan", "neutral"),
    ("transfer", "eight_plan"),
    ("eight_plan", "none_plan"),
    ("scheduled_zero", "neutral"),
    ("scheduled_zero", "eight_zero"),
    ("eight_zero", "neutral"),
)


def commands(draws, mode):
    """Only the decision mask changes. Preserve proposals and random actions by time index."""
    if mode == "scheduled":
        return draws
    if mode not in ("eight", "none"):
        raise ValueError(f"Unknown exploration schedule {mode!r}")
    prefix = PREFIX if mode == "eight" else 0
    return [(i < prefix, action, proposals) for i, (_, action, proposals) in enumerate(draws)]


def visit(net, body, seed, draws, plan):
    """Collect diagnostics after each real command. Nothing is fed back to the planner."""
    agent = ContextAgent(copy(net), "frozen", seed) if plan else Baseline()
    rewards = []
    active = 0

    def observe(agent, before, action, random, reward, crashes):
        nonlocal active
        rewards.append(reward)
        if not random and np.any(action):
            active += 1

    scores, _ = visit_body(agent, body, draws, horizon=2, reward=True, last_reward=0, observer=observe)
    return {
        **scores,
        "first_eight": float(np.mean(rewards[:PREFIX])),
        "after_eight": float(np.mean(rewards[PREFIX:])),
        "nonzero_plans": active,
    }


def measure(init, confirmation=CONFIRMATION, archives=None):
    original = transfer_results.indexed(json.loads(Path(confirmation).read_text()))
    if archives is None:
        model, _ = selection.fit(init, locked.CANDIDATE)
    else:
        model = demo.load(Path(archives) / f"{locked.CANDIDATE}-{init}.npz", centered=True)
    net = selection.configure(model, locked.CALIBRATION)
    trials = []
    for name, seed in product(locked.BODIES, locked.seeds(init)):
        body = locked.body(name, seed)
        draws = schedule(seed, 0, body.motors, STEPS, grid=False)
        row = {"body": name, "seed": seed, "exploratory": sum(int(flag) for flag, _, _ in draws)}
        for case, (mode, plan) in CASES.items():
            result = visit(net, locked.body(name, seed), seed, commands(draws, mode), plan)
            if case in ("transfer", "neutral"):
                # The two original conditions are replayed solely to verify the
                # weights, starts and schedules and measure the first 0.8 seconds.
                truth = original[case, init]["trials"][len(trials)]
                if (truth["body"], truth["seed"]) != (name, seed):
                    raise ValueError("Unpaired confirmation visit")
                if any(result[key] != truth[key] for key in ("mean", "crashes", "early", "late")):
                    raise ValueError(f"Replay differs from confirmation at {init}, {name}, {seed}, {case}")
            row[case] = result
        if len({row[k]["first_eight"] for k, (mode, _) in CASES.items() if mode != "none"}) != 1:
            raise ValueError("The first eight forced rewards must agree")
        trials.append(row)
    return {"init": init, "trials": trials}


def summarize(raw):
    """Keep the original seven-body weighting and resample whole fits, with tray separate."""
    runs = raw["runs"]
    if [r["init"] for r in runs] != list(locked.INITS) or raw["steps"] != STEPS or raw["prefix"] != PREFIX:
        raise ValueError("Expected the original fits and visit lengths")
    for row in runs:
        indices = [(t["body"], t["seed"]) for t in row["trials"]]
        if indices != list(product(locked.BODIES, locked.seeds(row["init"]))):
            raise ValueError("Expected complete paired trials in confirmation order")
    draws = np.random.default_rng(600).integers(len(runs), size=(20_000, len(runs)))
    output = {}
    for name in ("main", *locked.BODIES):
        names = screen.BODIES if name == "main" else (name,)
        rows = [[t for t in r["trials"] if t["body"] in names] for r in runs]
        metrics = {}
        scores = {}
        for case in CASES:
            values = [[t[case] for t in visits] for visits in rows]
            scores[case] = np.array([[s["mean"] for s in visits] for visits in values])
            flat = [s for visits in values for s in visits]
            metrics[case] = {
                "mean": float(scores[case].mean()),
                "after_eight": float(np.mean([s["after_eight"] for s in flat])),
                "crashes": sum(s["crashes"] for s in flat),
                "nonzero_plans": sum(s["nonzero_plans"] for s in flat),
            }
        paired = {
            f"{left}-{right}": transfer_results.paired(scores[left], scores[right], draws) for left, right in CONTRASTS
        }
        output[name] = {"metrics": metrics, "paired": paired}
    return output


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--confirmation", type=Path, default=CONFIRMATION)
    parser.add_argument("--archives", type=Path, help="Directory of reach-zero-{init}.npz files. Omit to retrain.")
    parser.add_argument("--summary", type=Path, help="Optional JSON file for the matched contrasts")
    args = parser.parse_args()
    files = [p.resolve() for p in (args.output, args.confirmation, args.summary) if p]
    if len(set(files)) != len(files):
        parser.error("Use separate files for confirmation, post hoc results and summary")
    jobs = [(i, args.confirmation, args.archives) for i in locked.INITS]
    run(
        args,
        jobs,
        measure,
        post_hoc=True,
        source=locked.CANDIDATE,
        calibration=locked.CALIBRATION,
        confirmation_sha256=sha256(args.confirmation.read_bytes()).hexdigest(),
        bodies=locked.BODIES,
        steps=STEPS,
        prefix=PREFIX,
        cases=CASES,
    )
    if args.summary:
        summary = summarize(json.loads(args.output.read_text()))
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
