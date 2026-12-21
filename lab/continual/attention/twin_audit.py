"""Replay matched and exchanged feedback on one common panel of generated menus."""

import argparse
import hashlib
import json
from functools import lru_cache
from itertools import islice, product
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .. import selection
from ..goals import _score
from ..run import run
from . import command_audit as audit
from . import learning, motion, physics_study, scale, transfer_audit, trust

SEED = 7333
PREFIX = 32
CASES = tuple(k for k, (_, model) in learning.CASES["twins"].items() if model.startswith("small-"))
KEYS = tuple(product(CASES, selection.INITS))
GROUPS = tuple(product(range(len(audit.SHAPES)), range(len(audit.FAMILIES)), audit.DELAYS))
SOURCE = trust.FOLDER / "data/twin-audit.json"
CACHE = trust.CACHE / "twin-audit"


class Visit(NamedTuple):
    readings: np.ndarray
    actions: np.ndarray
    menu: np.ndarray
    outcomes: np.ndarray
    histories: np.ndarray
    values: np.ndarray


def settings():
    return {
        "seed": SEED,
        "prefix": PREFIX,
        "groups": GROUPS,
        "starts": audit.WORLDS,
        "goals": ("original", "opposite", "source"),
        "choices": ("forecast", "measured"),
        "rule": "adaptive",
        "proposals": "radius-square",
    }


def visits(seed):
    """Keep simulated outcomes outside the inputs passed to each frozen observer."""
    for layout, slot, delay in GROUPS:
        sensors = audit.SHAPES[layout][0]
        pairs = [(i, j) for i in range(sensors) for j in range(sensors) if i != j and max(i, j) >= 2]
        rng = np.random.default_rng([seed, 7334, layout, slot])
        states = audit.states(seed, layout, slot, "uniform", delay)
        for path, actions, menu, endpoints, goals, order in islice(states, audit.WORLDS):
            if len(actions) != PREFIX or menu[0].any():
                raise ValueError("Unexpected history or command menu")
            target = goals["independent"]
            original = tuple(range(min(sensors, 2)))
            tasks = [(original, target), (original, -target)]
            if sensors >= 4:
                tasks.append((pairs[rng.integers(len(pairs))], target))
            history = np.stack([_score(path[1:, wires], goal) for wires, goal in tasks])
            values = np.stack([_score(endpoints[..., wires], goal).mean(1) for wires, goal in tasks])
            yield Visit(path[:, order], actions, menu, endpoints[..., order], history, values)


@lru_cache(maxsize=1)
def panel(seed):
    """Generate once per worker. Every chunk must agree on every input and outcome."""
    paths = list(visits(seed))
    digest = hashlib.sha256()
    for path in paths:
        for array in path:
            array.setflags(write=False)
            digest.update(array.tobytes())
    return paths, digest.hexdigest()


def choose(net, visit):
    """Choose from predicted readings first. Then rescore the real branches offline."""

    def pick(adjustment, endpoints):
        scores = transfer_audit.score(net, adjustment, endpoints)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite reward prediction")
        return int(scores.mean(axis=1).argmax())

    original, choices, adjustments = None, [], []
    for rewards in visit.histories:
        seen = np.column_stack((visit.readings, np.r_[0.0, rewards]))
        observer = transfer_audit._restore(net, seen, visit.actions)
        forecast, adjustment = transfer_audit.forecast(observer, seen[-1], visit.menu)
        if original is not None and not np.array_equal(forecast, original):
            raise ValueError("Changing reward altered a motion forecast")
        original = forecast
        choices.append(pick(adjustment, forecast))
        adjustments.append(adjustment)
    return [[i, pick(a, visit.outcomes)] for i, a in zip(choices, adjustments, strict=True)]


def check_choices(choices, values):
    if len(choices) != len(values):
        raise ValueError("Incomplete panel")
    for indices, menu in zip(choices, values, strict=True):
        a = np.asarray(indices)
        if a.shape != (len(menu), 2) or a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= len(menu[0]):
            raise ValueError("Invalid choice for paired objective")


def measure(case, init, folder, controls, cache, force, expected):
    directory, model = learning.location("twins", case, folder, controls)
    path = motion.checkpoint(directory, model, init)
    fit = physics_study.read_fit(path, init, model)
    base = physics_study.read_fit(motion.checkpoint(controls, model, init), init, model)
    learning.verify(fit, learning.CASES["twins"][case][0], base["data"])
    paths, fingerprint = panel(SEED)
    if fingerprint != expected:
        raise ValueError("Synthetic panel changed")
    meta = {"case": case, "init": init, "sha256": fit["sha256"], "panel": fingerprint}
    chunk = cache / f"{case}-{init}.json"
    if chunk.is_file() and not force:
        record = json.loads(chunk.read_text())
        if any(record[key] != value for key, value in meta.items()):
            raise ValueError("Stale audit checkpoint or panel, use --force to regenerate")
    else:
        net = scale.load(path, model, "adaptive")
        record = {**meta, "choices": [choose(net, v) for v in paths]}
    check_choices(record["choices"], [v.values for v in paths])
    if force or not chunk.is_file():
        scale.save_json(chunk, record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=trust.CACHE / "twins")
    parser.add_argument("--controls", type=Path, default=scale.OUTPUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=CACHE.with_suffix(".json"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    paths, fingerprint = panel(SEED)
    jobs = [(case, i, args.folder, args.controls, args.cache, args.force, fingerprint) for case, i in KEYS]
    run(args, jobs, measure, panel=fingerprint, values=[v.values.tolist() for v in paths], **settings())
