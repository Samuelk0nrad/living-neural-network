"""Generate matched interventions, train on CUDA and replay frozen controllers on the CPU."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

from .. import selection
from ..data import SHAPES
from ..run import run
from . import motion, physics, scale, trust

OUTPUT = trust.CACHE / "physics"
SOURCE = trust.FOLDER / "data/physics.json"
CASES = {f"{condition}-{mode}": (condition, f"small-{mode}") for condition, mode in product(physics.CASES, scale.MODES)}
KEYS = tuple(product(CASES, selection.INITS))


def settings():
    return {**scale.settings(), "cases": CASES, "interventions": physics.CASES, "rules": ["adaptive"]}


def location(case, folder, controls):
    condition, model = CASES[case]
    return (controls if condition == "unchanged" else folder / condition), model


def read_fit(path, init, model):
    row = json.loads(path.with_suffix(".json").read_text())
    scale.verify_row(row, init, model, path)
    return row


def prepare(init, condition):
    start = perf_counter()
    data = [physics.dataset(init, i, condition) for i in range(len(SHAPES))]
    h = hashlib.sha256()
    for group in data:
        for a in group:
            h.update(a)
    print(f"Generated {condition} {init} in {perf_counter() - start:.2f} s", flush=True)
    return data, {8: h.hexdigest()}


def check_data(init, condition, folder, controls):
    _, hashes = prepare(init, condition)
    for mode in scale.MODES:
        path, model = location(f"{condition}-{mode}", folder, controls)
        row = read_fit(motion.checkpoint(path, model, init), init, model)
        if row["data"] != hashes[8]:
            raise ValueError(f"Different training data for {condition} {init} {mode}")
    print(f"Reproduced data for {condition} {init}", flush=True)


def train(folder, controls, resume):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this comparison")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    print("CUDA", torch.__version__, torch.cuda.get_device_name(), flush=True)
    for i in selection.INITS:
        check_data(i, "unchanged", folder, controls)
    # Construct one batch of simulated experience ahead while the GPU optimizes.
    tasks = iter(product(selection.INITS, tuple(physics.CASES)[1:]))
    with ThreadPoolExecutor(max_workers=1) as generator:
        current = next(tasks)
        batch = generator.submit(prepare, *current)
        while current is not None:
            init, condition = current
            data, hashes = batch.result()
            current = next(tasks, None)
            if current is not None:
                batch = generator.submit(prepare, *current)
            path = folder / condition
            path.mkdir(parents=True, exist_ok=True)
            for mode in scale.MODES:
                model = f"small-{mode}"
                checkpoint = motion.checkpoint(path, model, init)
                if resume and checkpoint.with_suffix(".json").exists():
                    row = read_fit(checkpoint, init, model)
                    if row["data"] != hashes[8]:
                        raise ValueError("Stale training samples")
                else:
                    scale.fit(init, model, path, data, hashes)
            del data
            print(f"Finished {condition} {init}", flush=True)


def collect(folder, controls, suffix):
    rows = []
    for case, init in KEYS:
        path, model = location(case, folder, controls)
        checkpoint = motion.checkpoint(path, model, init)
        row = (
            read_fit(checkpoint, init, model)
            if suffix == ".json"
            else json.loads(checkpoint.with_suffix(suffix).read_text())
        )
        if row["case"] != model or row["init"] != init:
            raise ValueError("Mispaired fit")
        rows.append({**row, "case": case})
    return rows


def measure(case, init, folder, controls, resume):
    path, model = location(case, folder, controls)
    control = CASES[case][0] == "unchanged"
    if control and not motion.checkpoint(path, model, init).with_suffix(".adaptive.json").exists():
        raise FileNotFoundError("Run the original scaling comparison first")
    result = scale.measure(init, model, "adaptive", path, resume or control)
    return {**result, "case": case}


def evaluate(args):
    training = collect(args.folder, args.controls, ".json")
    times = collect(args.folder, args.controls, ".times.json")
    tasks = [(k, i, args.folder, args.controls, args.resume) for k, i in KEYS]
    run(args, tasks, measure, training=training, times=times, **settings())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--controls", type=Path, default=scale.OUTPUT)
    parser.add_argument("--output", type=Path, default=trust.CACHE / "physics.json")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Reuse saved weights and matching evaluation records")
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--train-only", action="store_true")
    phase.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.train_only:
        train(args.folder, args.controls, args.resume)
    else:
        evaluate(args)
