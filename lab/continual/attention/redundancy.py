"""Replay each decision with more copies of exactly the same evidence."""

import json
from copy import deepcopy
from itertools import product

import numpy as np

from .. import demo, file_trials, latency_selection, scale_current, selection
from ..run import arguments, run
from . import screen, trust
from . import transfer_audit as audit

SOURCE = trust.FOLDER / "data/redundancy.json"
TIE = 1e-8
COPIES = (2, 4)
CONTROL = ("count", "original", "margin", "regret", "random", "movement", "score", "chosen")
METRICS = ("chosen", "margin", "regret", "movement", "gap", "scaled", "restored")
BODIES = screen.trials.BODIES


def multiply(net, scale):
    result = deepcopy(net)
    result.readout[2][:] *= scale
    return result


def estimate(net, seen, actions, menu):
    predicted, adjustment = audit.forecast(audit._restore(net, seen, actions), seen[-1], menu)
    scores = audit.score(net, adjustment, predicted)
    if not np.isfinite(scores).all() or not np.isfinite(predicted).all():
        raise ValueError("Non-finite score")
    return predicted, scores


def margin(scores):
    ordered = np.sort(scores.mean(axis=1))
    return float(ordered[-1] - ordered[-2])


def difference(a, b):
    if a.shape != b.shape:
        raise ValueError("Misaligned readings")
    return float(np.max(np.abs(a - b)))


def probe(models, owner, body, seen, actions, menus, targets, recent_failure, actual_command):
    del targets, recent_failure
    menu = menus[0]
    net = models[owner]
    motion, score = estimate(net, seen, actions, menu)
    pick = int(score.mean(1).argmax())
    if not np.array_equal(menu[pick], actual_command):
        raise ValueError("Failed to reconstruct the driver's original choice")
    reverse = np.column_stack((seen[:, :-1][:, ::-1], seen[:, -1]))
    motion_rev, score_rev = estimate(net, reverse, actions, menu)
    changed = []
    for copies in COPIES:
        repeated = np.column_stack((np.tile(seen[:, :-1], copies), seen[:, -1]))
        motion_dup, score_dup = estimate(net, repeated, actions, menu)
        scaled = estimate(models["scale", copies], seen, actions, menu)[1]
        restored = estimate(models["undo", copies], repeated, actions, menu)[1]
        changed.append(
            [
                int(score_dup.mean(1).argmax()),
                margin(score_dup),
                None,
                difference(motion_dup, np.tile(motion, copies)),
                difference(score_dup, score),
                difference(score_dup, scaled),
                difference(restored, score),
            ]
        )
    measured, rewards, _ = audit.branches(body, menu)
    mean = rewards.mean(1)
    regret = mean.max() - mean
    for row in changed:
        row[2] = float(regret[row[0]])
    control = [
        len(menu),
        pick,
        margin(score),
        float(regret[pick]),
        float(regret.mean()),
        difference(motion_rev[..., ::-1], motion),
        difference(score_rev, score),
        int(score_rev.mean(1).argmax()),
    ]
    return control, changed, measured[pick, 0], rewards[pick, 0]


def observers(net):
    result = {"adaptive": net}
    for copies in COPIES:
        factor = np.sqrt(copies)
        result["scale", copies] = multiply(net, factor)
        result["undo", copies] = multiply(net, 1 / factor)
    return result


def reference():
    raw = json.loads(screen.SOURCE.read_text())["runs"]
    return {
        (r["init"], delay, t["seed"], t["body"]): (t, r["source"])
        for r in raw
        if r["case"] == "adaptive"
        for delay, condition in ((0, "trials"), (40, "delayed"))
        for t in r[condition]
    }


def measure(init, name):
    path = trust.base_file(init, scale_current.REFERENCE)
    digest = file_trials.fingerprint(path)
    models = observers(trust.configure(demo.load(path, centered=True), "adaptive"))
    expected = reference()
    runs = []
    for delay, seed in product((0, 40), latency_selection.seeds(init)):
        stats, _, cells = audit.visit(models, "adaptive", name, seed, delay, inspect=probe)
        if expected[init, delay, seed, name] != (stats, digest):
            raise ValueError("Observed visit or frozen weights changed")
        runs.append({"init": init, "delay_ms": delay, "sha256": digest, "stats": stats, "cells": cells})
    return runs


def settings():
    return {
        "control": CONTROL,
        "fields": METRICS,
        "copies": COPIES,
        "checks": audit.CHECKS,
        "bodies": BODIES,
        "inits": selection.INITS,
        "tie": TIE,
        "ticks": audit.TICKS,
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, list(product(selection.INITS, BODIES)), measure, flatten=True, **settings())
