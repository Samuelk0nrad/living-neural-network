"""Compare decisions on the original GPU controller's trajectories without changing any choice."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np

from .. import file_trials, latency_selection, screen, selection
from ..attention import command_audit, motion, scale, transfer_audit
from . import data, study

CHECKS = (8, 31, 32, 63, 64, 127, 128, 223)
DELAYS = (0, 40)
DRIVER = "original"
COMMON = ("best", "random_regret", "zero_regret", "flat", "failure")
SCORES = (
    "menu_regret",
    "best_rate",
    "rank",
    "zero_rate",
    "motion_mse",
    "reward_mse",
    "realized",
    "endpoint_regret",
    "optimism",
    "no_failure_regret",
)
SOURCES = {k: study.FOLDER / "data" / f"{k}-decisions.json" for k in ("development", "fresh")}


def probe(models, owner, body, seen, actions, menus, targets, recent_failure, actual_command):
    """Freeze every choice before obtaining any simulator or endpoint diagnostic."""
    before, menu = seen[-1], menus[0]
    forecasts = {}
    for name, model in models.items():
        observer = transfer_audit._restore(model, seen, actions)
        predicted, adjust = transfer_audit.forecast(observer, before, menu)
        reward = transfer_audit.score(model, adjust, predicted)
        forecasts[name] = (predicted, reward, adjust, int(reward.mean(1).argmax()))
    chosen = forecasts[owner][-1]
    if not np.array_equal(menu[chosen], actual_command):
        raise ValueError("The reconstructed driver chose another action")
    endpoints, rewards, failures = transfer_audit.branches(body, menu)
    native = rewards.mean(1)
    regret = native.max() - native
    rows = []
    for name, (predicted, score, adjust, j) in forecasts.items():
        # Offline only. Would perfect endpoints alone have avoided the mistake?
        ideal = transfer_audit.score(models[name], adjust, endpoints)
        measured = command_audit.metrics(predicted - before[:-1], score, endpoints - before[:-1], rewards)
        row = dict(
            measured,
            realized=native[j],
            endpoint_regret=regret[ideal.mean(1).argmax()],
            optimism=score[j].mean() - native[j],
            no_failure_regret=0 if failures.any() else regret[j],
        )
        rows.append([row[k] for k in SCORES])
    shared = {
        "best": native.max(),
        "random_regret": regret.mean(),
        "zero_regret": regret[0],
        "flat": float(regret.max() == 0),
        "failure": float(failures.any()),
    }
    return [shared[k] for k in COMMON], rows, endpoints[chosen, 0], rewards[chosen, 0]


def settings(phase, protocol=None):
    if phase == "development":
        models = study.MODELS
        inits = selection.INITS
        observers = (DRIVER, *data.METHODS)
        seeds = latency_selection.seeds
    elif phase in ("fresh", "stages", "coverage", "scoring", "balance") and protocol is not None:
        models = (protocol.gpu["candidate"][1],)
        inits = protocol.INITS
        if phase != "fresh":
            observers = protocol.observers
        else:
            observers = (DRIVER, "zero", protocol.gpu["candidate"][0], "fixed8", "adaptive")
        seeds = protocol.seeds
    else:
        raise ValueError("Choose development or the selected fresh test")
    return {
        "phase": phase,
        "models": models,
        "inits": inits,
        "observers": observers,
        "bodies": screen.BODIES,
        "seeds": [list(seeds(i)) for i in inits],
        "checks": CHECKS,
        "delays": DELAYS,
        "common": COMMON,
        "scores": SCORES,
    }


def identity(model, init, cfg, folder, controls, protocol):
    observers = {}
    digests = {}
    for name in cfg["observers"]:
        if protocol is None:
            path = motion.checkpoint(controls if name == DRIVER else folder / name, model, init)
            observers[name] = scale.load(path, model, "adaptive")
            digests[name] = file_trials.fingerprint(path)
        elif name == "world":
            path = motion.checkpoint(folder / name, model, init)
            observers[name] = scale.load(path, model, "adaptive")
            digests[name] = file_trials.fingerprint(path)
        else:
            from ..attention import transfer_confirm

            key = {DRIVER: "control", protocol.gpu["candidate"][0]: "candidate"}.get(name, name)
            observers[name], digests[name] = transfer_confirm.controller(protocol, folder, init, key)
    return observers, digests


def measure(cfg, model, init, body, folder, controls, protocol, resume):
    models, hashes = identity(model, init, cfg, folder, controls, protocol)
    return measure_loaded(cfg, model, init, body, folder, models, hashes, resume)


def measure_loaded(cfg, model, init, body, folder, models, hashes, resume, *, factory=screen.body):
    """Audit the ordered observers with one designated, frozen driver."""
    if tuple(models) != tuple(cfg["observers"]) or hashes.keys() != models.keys():
        raise ValueError("Unexpected decision observers or file identities")
    phase = cfg["phase"]
    path = folder / ("audit" if phase in SOURCES else "audit-" + phase) / f"{model}-{init}-{body}.json"
    seeds = cfg["seeds"][cfg["inits"].index(init)]
    ident = {"phase": phase, "model": model, "init": init, "body": body, "sha256": hashes, "seeds": seeds}
    if resume and path.exists():
        doc = json.loads(path.read_text())
        if any(doc.get(k) != v for k, v in ident.items()):
            raise ValueError("A prior decision audit used different files or starts")
        return doc
    records = []
    for delay in DELAYS:
        visits, common, results = [], [], []
        for seed in seeds:
            actual, _, cells = transfer_audit.visit(
                models, DRIVER, body, seed, delay, inspect=probe, checks=CHECKS, factory=factory
            )
            visits.append(actual)
            common.append([row[0] for row in cells])
            results.append([row[1] for row in cells])
        # Include the exact visit identities instead of another copy of the complete baseline archive.
        records.append([fingerprint(visits), np.mean(common, axis=0).tolist(), np.mean(results, axis=0).tolist()])
    doc = {**ident, "rows": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    scale.save_json(path, doc)
    return doc


def fingerprint(visits):
    return hashlib.sha256(json.dumps(visits, sort_keys=True, allow_nan=False).encode()).hexdigest()


def keys(cfg):
    return tuple(product(cfg["models"], cfg["inits"], cfg["bodies"]))


def run(phase, jobs, folder, controls, resume, partial, output, protocol=None):
    cfg = settings(phase, protocol)
    records = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = {}
        for model, i, body in keys(cfg):
            if partial and any(
                not study.path(folder, k + "-" + model, i).with_suffix(".json").exists() for k in data.METHODS
            ):
                continue
            future = pool.submit(measure, cfg, model, i, body, folder, controls, protocol, resume)
            pending[future] = (model, i, body)
        for n, f in enumerate(as_completed(pending), 1):
            records[pending[f]] = f.result()
            print(f"{n}/{len(pending)}", *pending[f], flush=True)
    if not partial:
        output.parent.mkdir(exist_ok=True, parents=True)
        scale.save_json(output, {"numpy": np.__version__, **cfg, "runs": [records[k] for k in keys(cfg)]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=SOURCES)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--controls", type=Path, default=scale.OUTPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--partial", action="store_true", help="Cache complete development groups only. No report.")
    args = parser.parse_args()
    protocol = None
    if args.phase == "fresh":
        if args.partial:
            parser.error("Wait for all fresh training files")
        from . import confirm

        protocol = confirm.nominated()
    run(
        args.phase,
        args.jobs,
        args.folder or study.CACHE / args.phase,
        args.controls,
        args.resume,
        args.partial,
        args.output or study.CACHE / f"{args.phase}-decisions.json",
        protocol,
    )
