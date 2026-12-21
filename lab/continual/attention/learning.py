"""Paired experiments with width-dependent Adam steps and alternate labels for one trajectory."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

from .. import selection
from ..data import SHAPES
from ..run import run
from . import motion, physics_study, scale, trust, twin_data

POWERS = {"root": 0.5, "inverse": 1.0}
PAIRS = {
    source + "-" + loss: (source, loss) for source, loss in product(("opposite", "source"), ("labels", "contrast"))
}
GRID = {
    "width": (("medium", "large", "largest"), ("base", *POWERS)),
    "twins": (("small", "large"), ("base", *PAIRS)),
}
CASES = {
    name: {
        f"{variant}-{size}-{mode}": (variant, f"{size}-{mode}")
        for variant, size, mode in product(variants, sizes, scale.MODES)
    }
    for name, (sizes, variants) in GRID.items()
}
MATCHES = {
    name: {k: "base-" + model for k, (variant, model) in cases.items() if variant != "base"}
    for name, cases in CASES.items()
}
SOURCES = {k: trust.FOLDER / "data" / (k + ".json") for k in GRID}


def settings(name):
    return {
        **scale.settings(),
        "study": name,
        "cases": CASES[name],
        "interventions": POWERS if name == "width" else PAIRS,
        "rules": ["adaptive"],
    }


def location(name, case, folder, controls):
    variant, model = CASES[name][case]
    return (controls if variant == "base" else folder / variant), model


def keys(name):
    return tuple(product(CASES[name], selection.INITS))


def source(variant):
    return PAIRS[variant][0] if variant in PAIRS else "original"


def options(variant):
    if variant in PAIRS:
        return {"twins": PAIRS[variant][1]}
    if variant in POWERS:
        return {"step_power": POWERS[variant]}
    if variant != "base":
        raise ValueError("Unknown training rule")
    return {}


def prepare(init, stream):
    """Fingerprint the baseline and the augmented samples separately, before GPU casting."""
    if stream == "original":
        return scale.prepare(init)
    data = [twin_data.dataset(init, i, 8, stream) for i in range(len(SHAPES))]
    original, full = hashlib.sha256(), hashlib.sha256()
    for group in data:
        for i, a in enumerate(group):
            if i < 3:
                original.update(a)
            full.update(a)
    return data, {"original": original.hexdigest(), 8: full.hexdigest()}


def verify(fit, variant, original, digest=None):
    if {k: fit[k] for k in ("twins", "step_power") if k in fit} != options(variant):
        raise ValueError("Wrong training objective or update factors")
    if (variant in PAIRS) != ("original_data" in fit) or fit.get("original_data", fit["data"]) != original:
        raise ValueError("Changed original samples")
    if digest is not None and fit["data"] != digest:
        raise ValueError("Training labels do not match simulation")


def train(name, folder, controls, resume):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for these experiments")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    streams = tuple(dict.fromkeys(source(v) for v in GRID[name][1][1:]))
    tasks = iter(product(selection.INITS, streams))
    with ThreadPoolExecutor(max_workers=1) as generator:
        current = next(tasks)
        batch = generator.submit(prepare, *current)
        while current is not None:
            init, stream = current
            data, hashes = batch.result()
            current = next(tasks, None)
            if current is not None:
                batch = generator.submit(prepare, *current)
            original = hashes.get("original", hashes[8])
            for case, (variant, model) in CASES[name].items():
                directory, _ = location(name, case, folder, controls)
                path = motion.checkpoint(directory, model, init)
                if variant == "base":
                    fit = physics_study.read_fit(path, init, model)
                    verify(fit, variant, original)
                    continue
                if source(variant) != stream:
                    continue
                if resume and path.with_suffix(".json").exists():
                    fit = physics_study.read_fit(path, init, model)
                else:
                    print("Fitting", case, init, flush=True)
                    fit = scale.fit(init, model, directory, data, hashes, **options(variant))
                verify(fit, variant, original, hashes[8])
            del data
            print("Finished", name, stream, init, flush=True)


def measure(name, case, init, folder, controls, resume):
    directory, model = location(name, case, folder, controls)
    base = CASES[name][case][0] == "base"
    if base and not motion.checkpoint(directory, model, init).with_suffix(".adaptive.json").exists():
        raise FileNotFoundError("Run the original scaling comparison first")
    result = scale.measure(init, model, "adaptive", directory, resume or base)
    return {**result, "case": case}


def evaluate(name, args):
    training, times = [], []
    jobs = []
    for case, i in keys(name):
        directory, model = location(name, case, args.folder, args.controls)
        path = motion.checkpoint(directory, model, i)
        fit = physics_study.read_fit(path, i, model)
        timing = json.loads(path.with_suffix(".times.json").read_text())
        if (timing["case"], timing["init"]) != (model, i):
            raise ValueError("Wrong timing record")
        training.append({**fit, "case": case})
        times.append({**timing, "case": case})
        jobs.append((name, case, i, args.folder, args.controls, args.resume))
    run(args, jobs, measure, training=training, times=times, **settings(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=GRID)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--controls", type=Path, default=scale.OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--train-only", action="store_true")
    phase.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    args.folder = args.folder or trust.CACHE / args.study
    args.output = args.output or trust.CACHE / (args.study + ".json")
    if args.train_only:
        train(args.study, args.folder, args.controls, args.resume)
    else:
        evaluate(args.study, args)
