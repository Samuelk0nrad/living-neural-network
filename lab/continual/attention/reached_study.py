"""Reproduce the generated reached-state study on verified frozen checkpoints."""

from collections import defaultdict
from itertools import product

import numpy as np

from .. import file_trials
from ..run import arguments, run
from . import command_study as study
from . import motion, motion_command, reached, trust
from .reached import DRIVERS, HISTORIES, STARTS, STEPS, TAIL, audit

SOURCE = trust.FOLDER / "data/reached-states.json"
MODELS = (*DRIVERS, "original")
CELLS = tuple(product(HISTORIES, audit.DELAYS, audit.PREFIXES))
METRICS = (*study.METRICS, "first", "held")
REPLAN = ("replan2", "replan10")
PATH = ("mean", "power", "change")


def settings():
    return {
        "inits": study.INITS,
        "models": MODELS,
        "drivers": DRIVERS,
        "fields": ("source", "delay_ms", "prefix"),
        "cells": CELLS,
        "paths": PATH,
        "metrics": METRICS,
        "live_extra": REPLAN,
        "starts_per_cell": STARTS * len(audit.SHAPES) * len(audit.FAMILIES),
        "goal": "independent",
        "coordinates": "original",
        "continue": TAIL,
        "ticks": 4,
        "proposals": "radius-square",
    }


def checkpoints(init):
    refs = {case: meta["sha256"] for case, i, meta in motion_command.jobs() if i == init}
    return {case: refs[case] for case in MODELS}


def load(init, reference):
    nets = {}
    for case in MODELS:
        path = motion.checkpoint(motion.OUTPUT, case, init)
        if file_trials.fingerprint(path) != reference[case]:
            raise ValueError("Frozen weights changed")
        net = motion.load(path, case)
        for w in net.weights:
            w.setflags(write=False)
        nets[case] = net
    return nets


def paths(draw, models):
    for source, commands in draw.forced.items():
        yield source, reached.path(draw, commands=commands)
    for driver in DRIVERS:
        live = reached.path(draw, net=models[driver])
        yield driver, live
        yield "shuffle-" + driver, reached.path(draw, commands=draw.permute(live[STEPS].actions))


def collect(models, seed):
    results = defaultdict(lambda: defaultdict(list))
    for layout, slot, delay in product(range(len(audit.SHAPES)), range(len(audit.FAMILIES)), audit.DELAYS):
        draw = reached.draw(seed, layout, slot, delay)
        for source, snapshots in paths(draw, models):
            owner = source if source in DRIVERS else None
            for prefix, snap in snapshots.items():
                cell = results[source, delay, prefix]
                recent = snap.actions[-32:]
                cell["path"].append([snap.rewards.mean(), (recent**2).mean(), (np.diff(recent, axis=0) ** 2).mean()])
                command = snapshots[STEPS].actions[prefix] if prefix < STEPS else None
                scores = reached.probe(draw, snap, models, owner=owner, next_action=command)
                for case, rows in scores.items():
                    cell[case].extend(rows)
    rows = []
    for key in CELLS:
        cell = results[key]
        fields = (*METRICS, *REPLAN) if key[0] in DRIVERS else METRICS
        row = [np.mean(cell["path"], axis=0).tolist()]
        for case in DRIVERS:
            measured = audit._summary(cell[case])
            if measured["menus"] != settings()["starts_per_cell"]:
                raise ValueError("Missing or repeated starts")
            row.append([measured[field] for field in fields])
        rows.append(row)
    return rows


def measure(init):
    reference = checkpoints(init)
    nets = load(init, reference)
    seed = study.seed(init)
    rows = collect(nets, seed)
    return {"init": init, "seed": seed, "sha256": reference, "rows": rows}


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, [(i,) for i in study.INITS], measure, **settings())
