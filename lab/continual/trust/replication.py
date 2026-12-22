"""An independent replication of command ranking, with evidence and timing controls."""

import argparse
import hashlib
import json
from functools import partial
from itertools import product
from time import perf_counter
from typing import ClassVar

import numpy as np

from .. import worlds
from ..adaptation import model, results, study
from ..attention import transfer_confirm
from ..data import SHAPES
from ..decisions import audit
from . import (
    choices,
    common,
    distribution,
    diversity,
    fit,
    generate,
    relative,
    scenes,
    scoring,
    spec,
    visits,
)

CACHE = spec.CACHE / "repeat"
VISITS = CACHE / "visits"
ORDERS = {"endpoint": ("rank", "menu"), "average": ("average", "average-menu"), "noise": ("noisy",)}
CASES = ("original", *(case for group in ORDERS.values() for case in group))
BLANK = ("menu", "average-menu")
PAIRS = {"rank": ("menu",), "average": ("rank", "average-menu"), "average-menu": ("menu",), "noisy": ("rank",)}


class Protocol(visits.Protocol):
    allocation = (1020, 180000, 10209)
    gpu: ClassVar = {"original": visits.Protocol.gpu["original"]}


P = Protocol("trust", ",".join(CASES))
DRAWS = results.resample(P.INITS, P.allocation[2])


def history_for(case, history):
    if case not in CASES:
        raise ValueError("Unregistered replication")
    return np.zeros_like(history) if case in BLANK else history


class Rank(scoring.Rule):
    def scores(self, history, menu):
        return relative.scores("relative-regret", self.weights, history_for(self.case, history), menu)


def base(init):
    if init not in P.INITS:
        raise ValueError("Unexpected replication start")
    path = model.path(CACHE / "base", "original", init)
    row = json.loads(path.with_suffix(".json").read_text())
    study.check_fit(row, init, "original", path)
    return model.load(path, "original"), row["sha256"]


def load(init, case, fingerprint):
    if case not in CASES[1:]:
        raise ValueError("Unknown replication checkpoint")
    path = CACHE / str(init) / (case + ".npz")
    row = json.loads(path.with_suffix(".json").read_text())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if (row["init"], row["case"], row["base"], row["sha256"]) != (init, case, fingerprint, sha):
        raise ValueError("Wrong method or source network in replication")
    with np.load(path, allow_pickle=False) as archive:
        w = dict(archive)
    if not w or any(not np.isfinite(a).all() for a in w.values()):
        raise ValueError("Incomplete replication parameters")
    return Rank(case, w), scoring.key(fingerprint, case, sha), row


def controller(protocol, folder, init, case):
    net, digest = base(init)
    if case == "original":
        return net, digest
    rule, key, _ = load(init, case, digest)
    return scoring.Controller(net, rule), key


def menus(net, init, mode, device):
    import torch

    if mode == "average":
        from .integrated import Scene
    elif mode not in ORDERS:
        raise ValueError("Unknown timing")
    columns = ("history", "menu", "rewards")
    chunks = []
    with torch.inference_mode():
        for layout, slot in product(range(len(SHAPES)), range(len(worlds.FAMILIES))):
            factory = scenes.Scene
            if mode == "average":
                factory = Scene
            elif mode == "noise":
                stream = [init, generate.SPLITS["post"][1], layout, slot, 10035]
                factory = partial(diversity.Mixed, recipe="noise", net=net, stream=stream)
            chunks.extend(generate.menus(net, init, "post", layout, slot, device, factory=factory))
    data = {k: np.concatenate([block[k] for block in chunks]) for k in columns}
    return tuple(data.values()), generate.digest(data)


def train(init, mode, device, resume):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    out = CACHE / str(init)
    out.mkdir(parents=True, exist_ok=True)
    net, fingerprint = base(init)
    cases = ORDERS[mode]
    if resume and all((out / (case + ".json")).exists() and (out / (case + ".npz")).exists() for case in cases):
        for case in cases:
            row = load(init, case, fingerprint)[2]
            if (row["device"], row["mode"], row["version"]) != (device, mode, 1):
                raise ValueError("Cannot reuse a different post-training method")
        return
    start = perf_counter()
    (h, m, y), digest = menus(net, init, mode, device)
    gen = perf_counter() - start
    impact = distribution.impact(h, m, y)
    for case in cases:
        start = perf_counter()
        params = relative.fit("relative-regret", history_for(case, h), m, y, seed=init, device=device)
        path = out / (case + ".npz")
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.savez(stream, **params)
        tmp.replace(path)
        doc = {
            "init": init,
            "case": case,
            "base": fingerprint,
            "version": 1,
            "mode": mode,
            "device": device,
            "data": digest,
            "schedule": fit.schedule(init, len(h)),
            "updates": len(h) * relative.EPOCHS // relative.BATCH,
            "impact": impact,
            "generation_seconds": gen,
            "seconds": perf_counter() - start,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        tmp.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        tmp.replace(path.with_suffix(".json"))
        load(init, case, fingerprint)
        print(init, case, digest, round(doc["seconds"], 2), "s", flush=True)


def collect(init, name, resume):
    path = CACHE / "common" / f"{init}-{name}.npz"
    net, digest = base(init)
    identity = json.dumps([init, name, list(P.seeds(init)), digest, audit.DELAYS, audit.CHECKS])
    if resume and path.exists():
        with np.load(path, allow_pickle=False) as f:
            if str(f["identity"]) != identity:
                raise ValueError("Wrong shared histories")
        return
    data = []
    for delay, seed in product(audit.DELAYS, P.seeds(init)):
        cells, stats = common.replay({"original": net}, name, seed, delay)
        common.verified(init, name, seed, delay, stats, folder=VISITS)
        data.extend(cells)
    arrays = {k: np.stack([r[k] for r in data]) for k in data[0]}
    with path.with_suffix(".part").open("wb") as stream:
        np.savez(stream, identity=np.array(identity), sha256=np.array(generate.digest(arrays)), **arrays)
    path.with_suffix(".part").replace(path)


def read_cache():
    inputs, weights, records = [], {}, []
    for init in P.INITS:
        _, digest = base(init)
        for case in CASES[1:]:
            rule, _, metadata = load(init, case, digest)
            weights[init, case] = rule.weights
            records.append(metadata)
        for name in P.BODIES:
            with np.load(CACHE / "common" / f"{init}-{name}.npz", allow_pickle=False) as f:
                data = dict(f)
            identity = json.dumps([init, name, list(P.seeds(init)), digest, audit.DELAYS, audit.CHECKS])
            if str(data.pop("identity")) != identity or str(data.pop("sha256")) != generate.digest(data):
                raise ValueError("Incomplete common histories")
            inputs.append(data)
    tapes = {
        k: np.concatenate([r[k] for r in inputs]).reshape(len(P.INITS), -1, *inputs[0][k].shape[1:]) for k in inputs[0]
    }
    return tapes, weights, records


def evaluate(tapes, weights):
    blocks = []
    for pos, init in enumerate(P.INITS):
        sample = {key: value[pos] for key, value in tapes.items()}
        rules = {case: scoring.Rule(case, {}) for case in ("original", "prior")}
        rules.update({case: Rank(case, weights[init, case]) for case in CASES[1:]})
        blocks.append(choices.projections(sample, rules, include_cross=False))
    costs = {
        case: {k: np.stack([r[case][k] for r in blocks]).reshape(len(blocks), *choices.SHAPE) for k in blocks[0][case]}
        for case in blocks[0]
    }
    return {
        name: choices.group(costs, cohort, draws=DRAWS, pairs=PAIRS)
        for name, cohort in (("main", choices.MAIN), ("transfer", choices.EXTRA))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("base", "fit", "visits", "common"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--inits", nargs="+", type=int, choices=P.INITS, default=P.INITS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--modes", nargs="+", choices=ORDERS, default=tuple(ORDERS))
    args = parser.parse_args()
    if args.phase == "base":
        study.train(CACHE / "base", ("original",), args.inits, args.resume)
    elif args.phase == "fit":
        for seed, method in product(args.inits, args.modes):
            train(seed, method, args.device, args.resume)
    elif args.phase == "visits":
        visits.visit(args.cases, args.inits, args.jobs, args.resume, p=P, folder=VISITS, loader=controller)
    else:
        (CACHE / "common").mkdir(parents=True, exist_ok=True)
        jobs = {(i, b): (i, b, args.resume) for i, b in product(args.inits, P.BODIES)}
        transfer_confirm.execute(collect, jobs, args.jobs)
