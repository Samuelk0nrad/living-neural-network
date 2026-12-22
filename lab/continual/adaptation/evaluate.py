"""Run the same whole visits as Round 8 and replay both sets of frozen driver decisions."""

import argparse
import json
from copy import copy
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from .. import file_trials, motion_check, screen
from ..attention import motion, scale, transfer_confirm
from ..decisions import audit, confirm
from . import model, study

SOURCE = study.FOLDER / "data/visits.json"
DECISIONS = {k: SOURCE.with_name(k + ".json") for k in ("decisions", "bridge")}
OLD = study.CACHE / "anchor/original"
NEW_DRIVER = "new-original"
BYPASS = "no-slope/"
EQUAL = "equal/"


class Protocol(transfer_confirm.Protocol):
    def __post_init__(self):
        if self.study not in study.COHORTS or self.chosen != "original":
            raise ValueError("Unexpected baseline or study")

    @property
    def recipes(self):
        return study.COHORTS[self.study][0]

    @property
    def allocation(self):
        return study.COHORTS[self.study][1]

    @property
    def folder(self):
        return study.CACHE / study.COHORTS[self.study][2]

    @property
    def name(self):
        return "visits" if self.study == "adaptation" else self.study

    @property
    def source(self):
        return SOURCE.with_name(self.name + ".json")

    @property
    def audits(self):
        if self.study == "adaptation":
            return DECISIONS
        phases = ("decisions", "transfer") if self.study == "replication" else ("decisions",)
        return {phase: self.source.with_name(f"{self.name}-{phase}.json") for phase in phases}

    @property
    def PRIMARY(self):
        return tuple(self.recipes)

    @property
    def gpu(self):
        return {k: (k, r.architecture, "adaptive") for k, r in self.recipes.items()}

    @property
    def CASES(self):
        return {k: (f"{k}/{r.architecture}", 4, "adaptive", "radius-square") for k, r in self.recipes.items()}


PROTOCOL = Protocol("adaptation", "original")


def controller(protocol, folder, init, case):
    file = model.path(folder, case, init)
    return model.load(file, case), file_trials.fingerprint(file)


def visit(folder, cases, inits, jobs, resume, p=PROTOCOL):
    study.records(folder, cases, inits)
    work = {(k, i, j): (p, folder, k, i, j, resume) for k, i in product(cases, inits) for j in p.seeds(i)}
    transfer_confirm.execute(partial(transfer_confirm.assess, loader=controller), work, jobs)


def visits(folder, p=PROTOCOL):
    """Reuse the per-start files only when their seeds, recipe and weights agree."""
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


def diagnostic_copies(p):
    """The extra observers only replay choices. Each is paired with its source weights."""
    if p.study == "calibration":
        return {BYPASS + k: k for k in p.PRIMARY}
    if p.study == "selection":
        return {EQUAL + k: k for k in p.PRIMARY if k.endswith("select")}
    return {}


def settings(phase, p=PROTOCOL):
    if phase not in p.audits:
        raise ValueError("Unknown decision study")
    observers = (*p.PRIMARY, *diagnostic_copies(p))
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
        "bodies": tuple(b for b in p.BODIES if b not in screen.BODIES) if phase == "transfer" else screen.BODIES,
        "seeds": seeds,
        "checks": audit.CHECKS,
        "delays": audit.DELAYS,
        "common": audit.COMMON,
        "scores": audit.SCORES,
    }


def bypass(net):
    """Use the unscaled ridge coefficients without applying a new constructor penalty."""
    if net.variant != "full-slope" or net.penalty != 0.001:
        raise ValueError("Expected the live regressor")
    unscaled = copy(net)
    # CalibratedProbe.adjust returns immediately after the ridge fit for this setting.
    unscaled.variant = "ridge"
    return unscaled


def uniform(net):
    """Keep the projections and both learned feature branches, changing only sensor weights."""
    if not isinstance(net, model.Interaction) or not net.kind.endswith("select"):
        raise ValueError("Expected a sensor attention network")
    averaged = copy(net)
    averaged.kind = net.kind.removesuffix("select") + "uniform"
    return averaged


def observe(cfg, init, body, folder, old, resume, p=PROTOCOL):
    nets, hashes = {}, {}
    copies = diagnostic_copies(p)
    for key in cfg["observers"]:
        if key in copies:
            role = copies[key]
            edit = bypass if key.startswith(BYPASS) else uniform
            nets[key], hashes[key] = edit(nets[role]), hashes[role]
        elif key == audit.DRIVER and cfg["phase"] == "bridge":
            file = motion.checkpoint(old, model.BASE, init - 100)
            nets[key] = scale.load(file, model.BASE, "adaptive")
            hashes[key] = file_trials.fingerprint(file)
        else:
            role = audit.DRIVER if key == NEW_DRIVER else key
            nets[key], hashes[key] = controller(p, folder, init, role)
    factory = motion_check.body if cfg["phase"] == "transfer" else screen.body
    return audit.measure_loaded(cfg, model.BASE, init, body, folder, nets, hashes, resume, factory=factory)


def decisions(phase, folder, old, inits, jobs, resume, p=PROTOCOL):
    cfg = settings(phase, p)
    study.records(folder, p.CASES, inits)
    work = {(i, b): (cfg, i, b, folder, old, resume, p) for _, i, b in audit.keys(cfg) if i in inits}
    transfer_confirm.execute(observe, work, jobs)


def audits(phase, folder, p=PROTOCOL):
    cfg = settings(phase, p)
    files = [folder / ("audit-" + phase) / f"{k}-{i}-{b}.json" for k, i, b in audit.keys(cfg)]
    return {**cfg, "runs": [json.loads(file.read_text()) for file in files]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("visit", *DECISIONS, "transfer"))
    parser.add_argument("--old", type=Path, default=OLD)
    parser.add_argument("--jobs", type=int, default=1)
    args = study.arguments(parser)
    p = Protocol(args.cohort, "original")
    if args.phase == "visit":
        visit(args.folder, args.cases or p.CASES, args.inits, args.jobs, args.resume, p)
    else:
        if args.cases or args.phase not in p.audits:
            parser.error("Use a registered decision test with all observers")
        decisions(args.phase, args.folder, args.old, args.inits, args.jobs, args.resume, p)
