"""Train full predictors on CUDA and assess each frozen CPU file under two feedback rules."""

import argparse
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import (
    adaptive_reward,
    control_selection,
    file_trials,
    latency_selection,
    ring,
    selection,
)
from ..data import SHAPES
from . import motion, retrieval, scale_data, screen, trust

OUTPUT = trust.CACHE / "scale"
SOURCE = trust.FOLDER / "data/scale.json"
TIMES = SOURCE.with_name("scale-times.json")
SIZES = {
    "small": (48, 41, 16, 4058, 4073),
    "medium": (208, 193, 32, 49818, 49913),
    "large": (512, 480, 64, 277818, 276602),
    "largest": (1024, 960, 128, 1079610, 1075130),
}
# Number of 4096-visit blocks, passes, batch size, model size.
REGIMES = {
    "replay": (1, 8, 32, "small"),
    "fresh": (8, 1, 32, "small"),
    **{size: (8, 8, 256, size) for size in SIZES},
}
MODES = ("original", "attention", "signed")
CASES = {f"{regime}-{mode}": (regime, mode) for regime, mode in product(REGIMES, MODES)}
COMBINATIONS = {f"{case}/{rule}": (case, rule) for case, rule in product(CASES, trust.REFERENCE)}
ANCHORS = ("replay-original/fixed8", "replay-original/adaptive")
RATE = 0.002


def settings():
    return {
        "sizes": SIZES,
        "regimes": REGIMES,
        "cases": CASES,
        "rules": trust.REFERENCE,
        "inits": selection.INITS,
        "bodies": screen.trials.BODIES,
        "families": ring.FAMILIES,
        "lives": selection.LIVES,
        "ticks": 4,
        "proposals": "radius-square",
        "rate": RATE,
        "precision": "float32",
        "reward_penalty": 0.001,
        "strength": 60,
        "updates": motion.UPDATES,
    }


def dimensions(case):
    regime, mode = CASES[case]
    width, smaller, projection, p0, p = SIZES[REGIMES[regime][-1]]
    return (width, 0, p0) if mode == "original" else (smaller, projection, p)


class Predictor(retrieval.Predictor):
    """Reuse the pre-existing feedback rule without changing the model's architecture."""

    held = 0

    def adjust(self, memory, past=None):
        if not self.held:
            return super().adjust(memory, past)
        return adaptive_reward.adjusted(self, memory, past, super().adjust)


def model(init, case):
    w, d, p = dimensions(case)
    net = Predictor(init, w, 8, d, CASES[case][1])
    if sum(t.size for t in net.weights) != p or net.reward_window != 8 or net.penalty != 0.01:
        raise ValueError("Unexpected shared model")
    return net


def load(path, case, rule, *, factory=model):
    net = motion.load(path, case, factory=factory)
    if rule == "adaptive":
        net.window, net.held = adaptive_reward.CASES["last16-check2"]
        net.reward_window = net.window + net.held
    elif rule != "fixed8":
        raise ValueError("Unknown feedback rule")
    for w in net.weights:
        w.setflags(write=False)
    return net


def save_json(path, values):
    part = path.with_suffix(".json.part")
    part.write_text(json.dumps(values, separators=(",", ":"), allow_nan=False) + "\n")
    part.replace(path)


def prepare(init):
    """The smaller training set is the exact prefix of each layout's larger set."""
    maximum = max(r[0] for r in REGIMES.values())
    data = [scale_data.dataset(init, i, maximum) for i in range(len(SHAPES))]
    hashes = {}
    for count in (1, maximum):
        h = hashlib.sha256()
        for row in data:
            for a in row:
                h.update(a[: count * scale_data.PAIRS])
        hashes[count] = h.hexdigest()
    return data, hashes


def fit(
    init,
    case,
    folder,
    data,
    hashes,
    *,
    updates=motion.UPDATES,
    schedule=None,
    factory=model,
    pooling="sqrt",
    step_power=None,
    twins=None,
):
    from . import accelerated

    blocks, passes, batch = REGIMES[CASES[case][0]][:3] if schedule is None else schedule
    n = blocks * scale_data.PAIRS
    if len(data) != len(SHAPES) or any(len(a) < n for group in data for a in group):
        raise ValueError("Insufficient training examples for the chosen schedule")
    examples = [tuple(a[:n] for a in group) for group in data]
    plan = list(scale_data.schedule(init, blocks, passes, batch))
    if len(plan) != motion.UPDATES or any(len(i) != batch for _, i in plan):
        raise ValueError("Unequal update budget")
    if not 0 < updates <= len(plan) or updates % 8:
        raise ValueError("Choose complete blocks of the original schedule")
    metadata = {}
    if step_power is not None:
        metadata["step_power"] = step_power
    if twins is not None:
        metadata.update(twins=twins, original_data=hashes["original"])
    return train_scheduled(
        init,
        case,
        folder,
        examples,
        plan[:updates],
        hashes[blocks],
        lambda net: accelerated.Trainer(net, pooling=pooling, step_power=step_power, twins=twins),
        metadata,
        factory=factory,
    )


def train_scheduled(init, case, folder, examples, plan, digest, make_trainer, metadata, *, factory=model):
    """Time one fit and verify that the existing CPU inference path reloads the exact file."""
    import torch

    net = factory(init, case)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    trainer = make_trainer(net)
    trainer.prepare(examples, plan, rate=RATE)
    torch.cuda.synchronize()
    ready = perf_counter()
    trace = trainer.train()
    torch.cuda.synchronize()
    done = perf_counter()
    path = motion.checkpoint(folder, case, init)
    motion.save(net, path, case)
    restored = load(path, case, "fixed8", factory=factory)
    if any(not np.array_equal(a, b) for a, b in zip(net.weights, restored.weights, strict=True)):
        raise ValueError("Weight roundtrip failed")
    row = {
        "init": init,
        "case": case,
        "updates": len(trace),
        "parameters": sum(w.size for w in net.weights),
        "sha256": file_trials.fingerprint(path),
        "data": digest,
        "losses": trace.astype(float).reshape(8, -1).mean(1).tolist(),
        **metadata,
    }
    timing = {
        "init": init,
        "case": case,
        "sha256": row["sha256"],
        "setup_s": ready - start,
        "train_s": done - ready,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    save_json(path.with_suffix(".times.json"), timing)
    save_json(path.with_suffix(".json"), row)
    print(f"Trained {case} {init} in {done - ready:.2f} s, final block loss {row['losses'][-1]:.6g}", flush=True)
    return row


def verify_row(r, init, case, path=None, *, updates=motion.UPDATES, parameters=None):
    if parameters is None:
        parameters = dimensions(case)[2]
    if (
        (r["case"], r["init"], r["updates"], r["parameters"]) != (case, init, updates, parameters)
        or len(r["losses"]) != 8
        or not np.isfinite(r["losses"]).all()
        or min(r["losses"]) < 0
    ):
        raise ValueError("Unexpected training metadata")
    if path is not None and r["sha256"] != file_trials.fingerprint(path):
        raise ValueError("Different weights")


def measure(init, case, rule, folder, resume, updates=motion.UPDATES, *, factory=model, parameters=None):
    path = motion.checkpoint(folder, case, init)
    row = json.loads(path.with_suffix(".json").read_text())
    verify_row(row, init, case, path, updates=updates, parameters=parameters)
    key = case + "/" + rule
    target = path.with_suffix("." + rule + ".json")
    if resume and target.is_file():
        previous = json.loads(target.read_text())
        if (previous["sha256"], previous["init"], previous["case"]) != (row["sha256"], init, key):
            raise ValueError("Mismatched prior control visits")
        return previous
    net = load(path, case, rule, factory=factory)
    result = control_selection.assess(net, 4, "radius-square", latency_selection.seeds(init))
    record = {"case": key, "init": init, "sha256": row["sha256"], **result}
    save_json(target, record)
    print(
        "Assessed",
        key,
        init,
        *[round(float(np.mean([t["mean"] for t in result[k]])), 5) for k in ("trials", "delayed")],
        flush=True,
    )
    return record


def run(folder, output, jobs, *, resume=False, evaluate_only=False):
    if jobs < 1:
        raise ValueError("Use at least one assessment worker")
    if not evaluate_only:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this comparison")
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        print("CUDA", torch.__version__, torch.cuda.get_device_name(), flush=True)
    folder.mkdir(exist_ok=True, parents=True)
    trained = {}
    pending = {}
    finished = {}
    with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as workers:
        for i in selection.INITS:
            data = hashes = None
            for case in CASES:
                path = motion.checkpoint(folder, case, i)
                if evaluate_only or (resume and path.with_suffix(".json").exists()):
                    row = json.loads(path.with_suffix(".json").read_text())
                    verify_row(row, i, case, path)
                else:
                    if data is None:
                        data, hashes = prepare(i)
                    row = fit(i, case, folder, data, hashes)
                trained[case, i] = row
                for rule in trust.REFERENCE:
                    future = workers.submit(measure, i, case, rule, folder, resume)
                    pending[future] = (case + "/" + rule, i)
                for f in [f for f in pending if f.done()]:
                    finished[pending.pop(f)] = f.result()
        for f in as_completed(pending):
            finished[pending[f]] = f.result()
    training = [trained[k] for k in product(CASES, selection.INITS)]
    runs = [finished[k] for k in product(COMBINATIONS, selection.INITS)]
    times = [
        json.loads(motion.checkpoint(folder, k, i).with_suffix(".times.json").read_text())
        for k, i in product(CASES, selection.INITS)
    ]
    output.parent.mkdir(exist_ok=True, parents=True)
    save_json(output.with_name(output.stem + "-times.json"), times)
    save_json(output, {"numpy": np.__version__, **settings(), "training": training, "runs": runs})
    print(f"Saved {len(training)} fits and {len(runs)} assessments", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.output, args.jobs, resume=args.resume, evaluate_only=args.evaluate_only)
