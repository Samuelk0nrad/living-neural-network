"""Evaluate the six preselected GPU files and two published controls on 16 identical starts."""

import json
from itertools import product
from pathlib import Path

from .. import demo, file_trials, latency_check, screen, selection
from ..run import arguments, run
from . import checkpoint_choice, checkpoints, gpu_files_shortlist, motion, scale, trust

SOURCE = trust.FOLDER / "data/gpu-files.json"
SEEDS = tuple(range(94000, 94016))
REFERENCE = checkpoint_choice.REFERENCE
DEFAULT = checkpoint_choice.DEFAULT
CONTROLS = (REFERENCE, DEFAULT)


def controllers(rows, chosen):
    """Keep the original adaptive and fixed controls distinct from GPU fits with the same seed."""
    if tuple(i for i, _ in chosen) != selection.INITS or any(k not in scale.COMBINATIONS for _, k in chosen):
        raise ValueError("Expected the six preselected GPU controllers")
    old = checkpoint_choice.summarize(json.loads(checkpoints.SOURCE.read_text()))
    return [
        {"init": i, "case": k, "sha256": rows[i, k]["sha256"], "parameters": rows[i, k]["parameters"]}
        for i, k in chosen
    ] + [{"init": i, "case": k, "sha256": old[i, k]["sha256"], "parameters": 4058} for i, k in CONTROLS]


def settings(files):
    common = checkpoints.settings()
    return {
        **{k: v for k, v in common.items() if k not in ("seeds", "files", "rules")},
        "seeds": SEEDS,
        "controllers": files,
        "delay_ticks": latency_check.DELAYS["delayed"],
        "history": 8,
        "horizon": 2,
    }


def load(spec, folder=scale.OUTPUT):
    init, case = spec["init"], spec["case"]
    if (init, case) in CONTROLS:
        path = file_trials.FOLDER / file_trials.FILES[init][0]
        rule = case
    elif init in selection.INITS and case in scale.COMBINATIONS:
        training, rule = scale.COMBINATIONS[case]
        path = motion.checkpoint(folder, training, init)
    else:
        raise ValueError("Unexpected controller")
    if file_trials.fingerprint(path) != spec["sha256"]:
        raise ValueError(f"Different weights for {init} {case}")
    if (init, case) in CONTROLS:
        net = trust.configure(demo.load(path, centered=True), rule)
    else:
        net = scale.load(path, training, rule)
    if (
        net.history != 8
        or net.penalty != 0.001
        or net.reward_window != (8 if rule == "fixed8" else 18)
        or sum(w.size for w in net.weights) != spec["parameters"]
    ):
        raise ValueError("Unexpected controller settings")
    return net


def measure(spec, seed, folder):
    if seed not in SEEDS:
        raise ValueError("Not a designated development start")
    net = load(spec, folder)
    result = {**spec, "seed": seed}
    for timing in checkpoints.TIMINGS:
        trials = []
        for name in checkpoints.BODIES:
            row = latency_check.rollout(
                net, screen.body(name, seed), name, seed, timing, 4, transform=checkpoints.TRANSFORM
            )
            if row["decisions"] != 250 or row["proposals"] != 5000:
                raise ValueError("Changed the control budget")
            trials.append(row)
        result[timing] = trials
    return result


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--folder", type=Path, default=scale.OUTPUT)
    args = parser.parse_args()
    files = controllers(*gpu_files_shortlist.checked())
    for spec in files:
        load(spec, args.folder)
    jobs = [(spec, seed, args.folder) for seed, spec in product(SEEDS, files)]
    run(args, jobs, measure, **settings(files))
