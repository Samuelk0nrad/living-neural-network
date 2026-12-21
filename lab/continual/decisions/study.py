"""Train the registered menu treatments and evaluate each frozen file on the same starts."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np

from .. import selection
from ..attention import motion, physics_study, scale, scale_data, trust
from ..data import SHAPES
from . import data

CACHE = trust.CACHE.with_name("r8")
FOLDER = trust.FOLDER.with_name("round-8")
SOURCE = FOLDER / "data/development.json"
SIZES = ("small", "medium", "large")
MODELS = tuple(f"{size}-{mode}" for size, mode in product(SIZES, scale.MODES))
CASES = {f"{method}-{model}": (method, model) for model, method in product(MODELS, data.METHODS)}
KEYS = tuple(product(CASES, selection.INITS))
NAMES = {
    "original": "Original training",
    "zero": "Zero",
    "pairs": "All pairs",
    "soft": "Soft ranking",
    "regret": "Regret",
    "effects": "Effects",
}


def settings():
    return {
        **scale.settings(),
        "cases": CASES,
        "rules": ["adaptive"],
        "study": "menus",
        "methods": data.METHODS,
        "temperature": data.TEMPERATURE,
        "pair_batch": data.PAIR_BATCH,
        "menu_batch": data.MENU_BATCH,
        "menu_size": data.WIDTH,
        "commands_per_fit": data.BLOCKS * scale_data.EPISODES * len(SHAPES) * data.COMMANDS,
        "forecasts_per_fit": data.BRANCHES * motion.UPDATES,
    }


def gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)


def path(folder, case, init):
    method, model = CASES[case]
    return motion.checkpoint(folder / method, model, init)


def fit(directory, case, init, examples, plan, digest, resume):
    from .loss import Trainer

    method, model = CASES[case]
    target = motion.checkpoint(directory, model, init)
    if resume and target.with_suffix(".json").exists():
        row = physics_study.read_fit(target, init, model)
    else:
        print("Fitting", case, init, flush=True)
        row = scale.train_scheduled(
            init, model, target.parent, examples, plan, digest, lambda net: Trainer(net, method), {"method": method}
        )
    if row["data"] != digest or row.get("method") != method:
        raise ValueError(f"Different method or examples for {target}")
    return row


def measure(folder, case, init, resume):
    method, model = CASES[case]
    result = scale.measure(init, model, "adaptive", folder / method, resume)
    return {**result, "case": case}


def archive(folder, destination, results):
    training, times = [], []
    for case, init in KEYS:
        target = path(folder, case, init)
        row = physics_study.read_fit(target, init, CASES[case][1])
        timing = json.loads(target.with_suffix(".times.json").read_text())
        if row.get("method") != CASES[case][0] or timing["case"] != row["case"]:
            raise ValueError("Mismatched training record")
        training.append({**row, "case": case})
        times.append({**timing, "case": case})
    raw = {
        "numpy": np.__version__,
        # The archive validator checks the on-disk JSON schema. Canonicalize
        # the tuple-valued configuration before validating an in-memory run.
        **json.loads(json.dumps(settings())),
        "training": training,
        "times": times,
        "runs": [results[k] for k in KEYS],
    }
    from ..attention import physics_choice

    physics_choice.check_records(raw, settings(), KEYS, CASES)
    destination.parent.mkdir(exist_ok=True, parents=True)
    scale.save_json(destination, raw)
    print(f"Saved {len(training)} paired training and assessment records to {destination}", flush=True)


def run(folder, destination, jobs, *, resume, evaluate_only):
    if jobs < 1:
        raise ValueError("Use at least one evaluation worker")
    if not evaluate_only:
        gpu()
    finished, pending = {}, {}

    def record(future):
        key = pending.pop(future)
        finished[key] = future.result()
        print(f"Evaluated {len(finished)}/{len(KEYS)}", *key, flush=True)

    # Inference workers load only the numeric checkpoints. Spawn keeps the
    # parent's CUDA context and any allocated training samples out of workers.
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as workers:
        for i in selection.INITS:
            if not evaluate_only:
                examples, digest = data.prepare(i)
                plan = data.schedule(i)
            for case in CASES:
                if not evaluate_only:
                    fit(folder / CASES[case][0], case, i, examples, plan, digest, resume)
                pending[workers.submit(measure, folder, case, i, resume)] = (case, i)
                for f in [f for f in pending if f.done()]:
                    record(f)
            if not evaluate_only:
                del examples
        for f in as_completed(pending):
            record(f)
    archive(folder, destination, finished)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=CACHE / "development")
    parser.add_argument("--output", type=Path, default=CACHE / "development.json")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.output, args.jobs, resume=args.resume, evaluate_only=args.evaluate_only)
