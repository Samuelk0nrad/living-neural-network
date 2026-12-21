"""Compare repeated and expanded experience at the same batch size and update count."""

import argparse
import hashlib
import json
import multiprocessing as mp
import re
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .. import selection
from ..data import SHAPES
from . import motion, scale, scale_data, trust

OUTPUT = trust.CACHE / "volume"
SOURCE = trust.FOLDER / "data/volume.json"
TIMES = SOURCE.with_name("volume-times.json")
RULE = "adaptive"
SIZES = ("small", "large")
MODELS = tuple(f"{size}-{mode}" for size, mode in product(SIZES, scale.MODES))
# Blocks of 4,096 generated visits, passes, examples per minibatch.
SCHEDULES = {"repeat": (8, 64, 2048), "expand": (64, 8, 2048)}
CASES = {f"{condition}-{model}": (condition, model) for condition, model in product(SCHEDULES, MODELS)}
KEYS = tuple(product(CASES, selection.INITS))


def settings():
    common = scale.settings()
    common.pop("regimes")
    return {
        **common,
        "sizes": {size: scale.SIZES[size] for size in SIZES},
        "schedules": SCHEDULES,
        "cases": CASES,
        "rules": (RULE,),
        "shapes": SHAPES,
        "pairs_per_layout_block": scale_data.PAIRS,
    }


def spec(case):
    """The original schedule is available for future paired fits outside this screen."""
    condition, _, model = case.partition("-")
    if model not in MODELS or condition not in (*SCHEDULES, "base"):
        raise ValueError(f"Unknown volume setting {case!r}")
    schedule = scale.REGIMES[scale.CASES[model][0]][:3] if condition == "base" else SCHEDULES[condition]
    return condition, model, schedule


def checkpoint(folder, case, init):
    condition, model, _ = spec(case)
    return motion.checkpoint(folder / condition, model, init)


def prepare(init, blocks=64):
    """Share the arrays across all fits for one seed. Repeat uses views into the same allocation."""
    if blocks not in (8, 64):
        raise ValueError("Use eight or 64 complete blocks")
    data = [scale_data.dataset(init, i, blocks) for i in range(len(SHAPES))]
    hashes = {}
    for count in dict.fromkeys((8, blocks)):
        digest = hashlib.sha256()
        for layout in data:
            for array in layout:
                digest.update(array[: count * scale_data.PAIRS])
        hashes[count] = digest.hexdigest()
    return data, hashes


def prefix(init, scale_folder=None):
    """Require the same eight blocks as all six earlier fits before any optimization."""
    if scale_folder is None:
        rows = json.loads(scale.SOURCE.read_text())["training"]
        rows = [r for r in rows if r["init"] == init and r["case"] in MODELS]
    else:
        paths = (motion.checkpoint(scale_folder, k, init) for k in MODELS)
        rows = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
    if len(rows) != len(MODELS) or {r["case"] for r in rows} != set(MODELS):
        raise ValueError("Missing or repeated scale reference")
    for r in rows:
        scale.verify_row(r, init, r["case"])
    hashes = {r["data"] for r in rows}
    if len(hashes) != 1 or not re.fullmatch("[0-9a-f]{64}", rows[0]["data"]):
        raise ValueError("Scale references disagree about the eight-block prefix")
    return rows[0]["data"]


def verify_row(row, init, case, path=None):
    """Validate a normalized record, preserving the original model name inside each checkpoint."""
    _, model, schedule = spec(case)
    if row["case"] != case or tuple(row.get("schedule", ())) != schedule:
        raise ValueError("Unexpected volume schedule")
    scale.verify_row({**row, "case": model}, init, model, path)
    if any(
        not isinstance(row.get(k), str) or not re.fullmatch("[0-9a-f]{64}", row[k])
        for k in ("sha256", "prefix", "data")
    ):
        raise ValueError("Invalid training digest")
    if (row["data"] == row["prefix"]) != (schedule[0] == 8):
        raise ValueError("The training sample does not match the volume setting")
    if path is not None:
        scale.load(path, model, RULE)


def fit(init, case, folder, data, hashes):
    """Reuse the original CUDA trainer, optimizer and checkpoint format."""
    condition, model, schedule = spec(case)
    if 8 not in hashes or schedule[0] not in hashes:
        raise ValueError("Missing prefix or training sample")
    source = scale.fit(init, model, folder / condition, data, hashes, schedule=schedule)
    if source["case"] != model or source["data"] != hashes[schedule[0]]:
        raise ValueError("Inconsistent training data or model")
    local = {**source, "schedule": list(schedule), "prefix": hashes[8]}
    row = {**local, "case": case}
    path = checkpoint(folder, case, init)
    verify_row(row, init, case, path)
    scale.save_json(path.with_suffix(".json"), local)
    return row


def record(folder, case, init, expected):
    """Check all three artifacts of a completed fit before reuse."""
    path = checkpoint(folder, case, init)
    local = json.loads(path.with_suffix(".json").read_text())
    timing = json.loads(path.with_suffix(".times.json").read_text())
    row = {**local, "case": case}
    verify_row(row, init, case, path)
    if local["case"] != spec(case)[1] or row["prefix"] != expected:
        raise ValueError("The model or the original eight blocks changed")
    if any(timing[k] != local[k] for k in ("init", "case", "sha256")) or any(
        not 0 < timing[k] < np.inf for k in ("setup_s", "train_s", "peak_bytes")
    ):
        raise ValueError("Mismatched or invalid GPU timings")
    return row, {**timing, "case": case}


def _cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    print("CUDA", torch.__version__, torch.cuda.get_device_name(), flush=True)


def train(folder, cases, inits, *, resume=False, scale_folder=None):
    """Generate at most one seed's long dataset at a time. Resume between whole fits."""
    ready = False
    for init in inits:
        expected = prefix(init, scale_folder)
        pending, seen = [], {}
        for case in cases:
            if resume and checkpoint(folder, case, init).with_suffix(".json").is_file():
                row, _ = record(folder, case, init, expected)
                count = spec(case)[2][0]
                if seen.setdefault(count, row["data"]) != row["data"]:
                    raise ValueError("Inconsistent training samples in cached fits")
            else:
                pending.append(case)
        if not pending:
            continue
        blocks = max(spec(k)[2][0] for k in pending)
        data, hashes = prepare(init, blocks)
        if hashes[8] != expected or any(seen[n] != hashes[n] for n in seen.keys() & hashes.keys()):
            raise ValueError("Generated data do not reproduce the matched training sample")
        if not ready:
            _cuda()
            ready = True
        for case in pending:
            print(f"Fitting {case} {init}", flush=True)
            fit(init, case, folder, data, hashes)
        del data


def _measure(job):
    folder, case, init, resume = job
    condition, model, _ = spec(case)
    row = scale.measure(init, model, RULE, folder / condition, resume)
    if (row["init"], row["case"]) != (init, f"{model}/{RULE}"):
        raise ValueError("Mismatched assessment record")
    return {**row, "case": case}


def evaluate(folder, output, jobs=1, *, resume=False, scale_folder=None):
    """Check the complete training grid before assessing the single predeclared feedback rule."""
    if jobs < 1:
        raise ValueError("Use at least one evaluation worker")
    prefixes = {i: prefix(i, scale_folder) for i in selection.INITS}
    training, times, samples = [], [], {}
    for case, init in KEYS:
        row, timing = record(folder, case, init, prefixes[init])
        group = (spec(case)[0], init)
        if samples.setdefault(group, row["data"]) != row["data"]:
            raise ValueError("Mismatched examples within a volume group")
        training.append(row)
        times.append(timing)
    tasks = [(folder, k, i, resume) for k, i in KEYS]
    if jobs == 1:
        runs = list(map(_measure, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(len(tasks), jobs), mp_context=mp.get_context("spawn")) as workers:
            runs = list(workers.map(_measure, tasks))
    if any(r["sha256"] != fit["sha256"] for r, fit in zip(runs, training, strict=True)):
        raise ValueError("Weights changed between training and evaluation")
    output.parent.mkdir(exist_ok=True, parents=True)
    scale.save_json(output.with_name(output.stem + "-times.json"), times)
    scale.save_json(output, {"numpy": np.__version__, **settings(), "training": training, "runs": runs})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=trust.CACHE / "volume.json")
    parser.add_argument(
        "--scale-folder", type=Path, help="Use local scale training records before scale.json is published"
    )
    parser.add_argument("--jobs", type=int, default=1, help="CPU evaluation workers")
    parser.add_argument("--resume", action="store_true", help="Reuse complete verified fits and assessments")
    parser.add_argument("--init", type=int, choices=selection.INITS, help="Train this seed only")
    parser.add_argument("--case", choices=CASES, help="Train this model and schedule only")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--train-only", action="store_true")
    phase.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if (args.init is not None or args.case) and not args.train_only:
        parser.error("--init and --case select partial fits and require --train-only")
    if not args.evaluate_only:
        cases = (args.case,) if args.case else CASES
        inits = (args.init,) if args.init is not None else selection.INITS
        train(args.folder, cases, inits, resume=args.resume, scale_folder=args.scale_folder)
    if not args.train_only:
        evaluate(args.folder, args.output, args.jobs, resume=args.resume, scale_folder=args.scale_folder)


if __name__ == "__main__":
    main()
