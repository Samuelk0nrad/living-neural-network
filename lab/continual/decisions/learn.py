"""Run one pretraining or post-training phase without running the comparison study."""

import argparse
from pathlib import Path

from .. import file_trials
from ..attention import motion, scale
from . import data, scoring, stages, study

REWARD_INPUTS = ("joint", *scoring.ROLES)


def run(folder, model, init, data_seed, *, world=None, method=None, reward_input=None):
    """With a parent file, keep its initialization and optionally change the procedural training data."""
    if model not in study.MODELS or min(init, data_seed) < 0:
        raise ValueError("Choose a known model and nonnegative seeds")
    if (world is None and method is not None) or (world is not None and method not in data.METHODS):
        raise ValueError("Only goal training takes a decision loss and a physics checkpoint")
    if reward_input is not None and (world is None or reward_input not in REWARD_INPUTS):
        raise ValueError("Choose a supported reward input for post-training only")
    target = motion.checkpoint(folder, model, init)
    if any(target.with_suffix(suffix).exists() for suffix in (".npz", ".json", ".times.json")):
        raise FileExistsError(f"Choose a new directory to preserve {target}")
    parent = None
    if world is not None:
        stages.physics_check(scale.load(world, model, "fixed8"), init, model)
        parent = file_trials.fingerprint(world)
    study.gpu()
    examples, digest = data.prepare(data_seed)
    plan = stages.split(data.schedule(data_seed))[int(world is not None)]
    meta = {
        "phase": 1 if world is None else 2,
        "method": method or "motion",
        "schedule": stages.fingerprint(plan),
        "data_seed": data_seed,
        "parent": parent,
    }
    if reward_input is not None:
        meta["reward_input"] = reward_input
    stages.fit_phase(init, model, folder, examples, plan, digest, meta, prior=world)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pretrain", "posttrain"))
    parser.add_argument("--out", type=Path, required=True, help="Directory for this phase's weights and metadata")
    parser.add_argument("--init", type=int, default=800, help="Initialization of the physics model")
    parser.add_argument("--data-seed", type=int, help="Use a different training sample, default is --init")
    parser.add_argument("--model", choices=study.MODELS, help="Defaults to the nominated architecture")
    parser.add_argument("--world", type=Path, help="Physics checkpoint for post-training")
    parser.add_argument("--method", choices=data.METHODS, help="Decision loss, defaults to the nominated method")
    parser.add_argument(
        "--reward-input",
        choices=REWARD_INPUTS,
        help="Post-training input to the reward loss. Defaults to joint training on forecasts.",
    )
    args = parser.parse_args()
    if args.phase == "pretrain" and (
        args.world is not None or args.method is not None or args.reward_input is not None
    ):
        parser.error("Pretraining only learns movement. Omit --world, --method and --reward-input")
    if args.phase == "posttrain" and args.world is None:
        parser.error("Post-training requires --world")
    method, model = args.method, args.model
    if model is None or (args.world is not None and method is None):
        default_method, default_model = study.CASES[stages.nominated().chosen]
        model = model or default_model
        if args.world is not None:
            method = method or default_method
    path = run(
        args.out,
        model,
        args.init,
        args.init if args.data_seed is None else args.data_seed,
        world=args.world,
        method=method,
        reward_input=args.reward_input,
    )
    print(path, file_trials.fingerprint(path))
