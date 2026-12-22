"""Run the same whole visits as Round 8 and replay both sets of frozen driver decisions."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path
from typing import ClassVar

import numpy as np

from .. import file_trials, screen
from ..attention import motion, scale, transfer_confirm
from ..decisions import audit, confirm
from . import model, study

SOURCE = study.FOLDER / "data/visits.json"
DECISIONS = {k: SOURCE.with_name(k + ".json") for k in ("decisions", "bridge")}
OLD = study.CACHE / "anchor/original"
NEW_DRIVER = "new-original"


class Protocol(transfer_confirm.Protocol):
    allocation = (study.INITS[0], 140000, 9109)
    PRIMARY = tuple(model.CASES)
    gpu: ClassVar[dict] = {k: (k, r.architecture, "adaptive") for k, r in model.CASES.items()}
    CASES: ClassVar[dict] = {
        k: (f"{k}/{r.architecture}", 4, "adaptive", "radius-square") for k, r in model.CASES.items()
    }

    def __post_init__(self):
        if (self.study, self.chosen) != ("adaptation", "original") or self.INITS != study.INITS:
            raise ValueError("Unexpected baseline or training seeds")


PROTOCOL = Protocol("adaptation", "original")


def controller(protocol, folder, init, case):
    file = model.path(folder, case, init)
    return model.load(file, case), file_trials.fingerprint(file)


def visit(folder, cases, inits, jobs, resume):
    study.records(folder, cases, inits)
    p = PROTOCOL
    work = {(k, i, j): (p, folder, k, i, j, resume) for k, i in product(cases, inits) for j in p.seeds(i)}
    transfer_confirm.execute(partial(transfer_confirm.assess, loader=controller), work, jobs)


def visits(folder):
    """Reuse the per-start files only when their seeds, recipe and weights agree."""
    p = PROTOCOL
    rows = study.records(folder, p.CASES, p.INITS)
    runs = []
    for fit in rows:
        k, i = fit["role"], fit["init"]
        chunks = [json.loads((folder / f"{k}-{i}-{j}.json").read_text()) for j in p.seeds(i)]
        run = transfer_confirm.join(p, k, i, chunks)
        if run["sha256"] != fit["sha256"]:
            raise ValueError("Different weights in control visit")
        runs.append(run)
    return {"numpy": np.__version__, **p.settings(), "training": rows, "runs": runs}


def settings(phase):
    if phase not in DECISIONS:
        raise ValueError("Unknown decision study")
    p = PROTOCOL
    observers = p.PRIMARY
    if phase == "bridge":
        observers = (audit.DRIVER, NEW_DRIVER, *observers[1:])
        earlier = confirm.nominated()
        seeds = [list(earlier.seeds(i - 100)) for i in p.INITS]
    else:
        seeds = [list(p.seeds(i)) for i in p.INITS]
    return {
        "phase": phase,
        "models": (model.BASE,),
        "inits": p.INITS,
        "observers": observers,
        "bodies": screen.BODIES,
        "seeds": seeds,
        "checks": audit.CHECKS,
        "delays": audit.DELAYS,
        "common": audit.COMMON,
        "scores": audit.SCORES,
    }


def observe(cfg, init, body, folder, old, resume):
    nets, hashes = {}, {}
    for key in cfg["observers"]:
        if key == audit.DRIVER and cfg["phase"] == "bridge":
            file = motion.checkpoint(old, model.BASE, init - 100)
            nets[key] = scale.load(file, model.BASE, "adaptive")
            hashes[key] = file_trials.fingerprint(file)
        else:
            role = audit.DRIVER if key == NEW_DRIVER else key
            nets[key], hashes[key] = controller(PROTOCOL, folder, init, role)
    return audit.measure_loaded(cfg, model.BASE, init, body, folder, nets, hashes, resume)


def decisions(phase, folder, old, inits, jobs, resume):
    cfg = settings(phase)
    study.records(folder, model.CASES, inits)
    work = {(i, b): (cfg, i, b, folder, old, resume) for _, i, b in audit.keys(cfg) if i in inits}
    transfer_confirm.execute(observe, work, jobs)


def audits(phase, folder):
    cfg = settings(phase)
    files = [folder / ("audit-" + phase) / f"{k}-{i}-{b}.json" for k, i, b in audit.keys(cfg)]
    return {**cfg, "runs": [json.loads(file.read_text()) for file in files]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("visit", *DECISIONS))
    parser.add_argument("--folder", type=Path, default=study.CACHE / "fresh")
    parser.add_argument("--old", type=Path, default=OLD)
    parser.add_argument("--inits", nargs="+", type=int, choices=study.INITS, default=study.INITS)
    parser.add_argument("--cases", nargs="+", choices=model.CASES)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.phase == "visit":
        visit(args.folder, args.cases or model.CASES, args.inits, args.jobs, args.resume)
    else:
        if args.cases:
            parser.error("Decision observers must be kept together")
        decisions(args.phase, args.folder, args.old, args.inits, args.jobs, args.resume)
