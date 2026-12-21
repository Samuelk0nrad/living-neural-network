"""Separate sensor prediction from goal learning, with cold, restart and joint controls."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np

from .. import file_trials
from ..attention import motion, scale, transfer_confirm
from . import confirm, data, selection, study

HALF = motion.UPDATES // 2
SOURCE = study.FOLDER / "data/stages.json"
FOLDER = study.CACHE / "fresh"
FIRST = ("world", "jointfirst")
PARENTS = {"physics": "world", "restart": "jointfirst", "cold": None, "physicszero": "world"}
ROLES = (*FIRST, *PARENTS)
LABELS = {
    "world": "Before goal training",
    "physics": "Physics first",
    "restart": "Restart",
    "cold": "Cold",
    "physicszero": "Physics then zero",
    "candidate": "Joint",
}


class Protocol(confirm.Protocol):
    """Reuse the fresh experiment's starts, models and optimizer settings without changing its test."""

    @property
    def gpu(self):
        method, model = study.CASES[self.chosen]
        return {
            **super().gpu,
            **{
                role: (role + "-" + ("zero" if role == "physicszero" else method), model, "adaptive")
                for role in PARENTS
            },
        }

    @property
    def original(self):
        return confirm.Protocol(self.study, self.chosen, self.eligible)

    def settings(self):
        return {
            **super().settings(),
            "study": "stages",
            "half": HALF,
            "parents": PARENTS,
            "new_visits": tuple(PARENTS),
        }


def nominated(path=study.SOURCE):
    return Protocol("menus", *selection.nominated(path))


def objective(method, role):
    if role not in ROLES or method not in data.METHODS[1:]:
        raise ValueError("Expected a designated stage and a comparison objective")
    return {"world": "motion", "physicszero": "zero"}.get(role, method)


def split(plan):
    """Keep global batch order fixed, including partial passes through the memory."""
    if any(len(part) != motion.UPDATES for part in plan) or len(plan) != 3:
        raise ValueError("Expected the complete joint update schedule")
    return tuple(tuple(x[start : start + HALF] for x in plan) for start in (0, HALF))


def fingerprint(schedule):
    digest = hashlib.sha256()
    for x in schedule:
        digest.update(np.ascontiguousarray(x, dtype="<i8"))
    return digest.hexdigest()


def starting_model(init, model, prior):
    """Restore numeric weights only. Inference uses a different reward penalty."""
    net = scale.model(init, model)
    if prior is not None:
        source = scale.load(prior, model, "fixed8")
        for a, b in zip(source.weights, net.weights, strict=True):
            np.copyto(b, a)
    return net


def metadata(role, method, schedule_hash, parent):
    return {
        "phase": 1 if role in FIRST else 2,
        "method": objective(method, role),
        "schedule": schedule_hash,
        "parent": parent,
    }


def physics_check(net, init, model):
    """The motion-only checkpoint can contain no trained reward weights."""
    original = scale.model(init, model)
    n = len(net.dynamics.weights)
    # The trainer casts the complete parameter vector to float32 before updating.
    same = [np.array_equal(w, a.astype(np.float32)) for w, a in zip(net.weights, original.weights, strict=True)]
    if not all(same[n:]) or all(same[:n]):
        raise ValueError("Expected learned motion and untouched reward weights")


def train(protocol, folder, resume):
    from .loss import Trainer
    from .pretrain import PhysicsTrainer

    study.gpu()
    method, model = study.CASES[protocol.chosen]
    for init in protocol.INITS:
        examples, digest = data.prepare(init)
        plans = split(data.schedule(init))
        for role in ROLES:
            plan = plans[int(role not in FIRST)]
            prev = PARENTS.get(role)
            prior = motion.checkpoint(folder / prev, model, init) if prev else None
            meta = metadata(role, method, fingerprint(plan), file_trials.fingerprint(prior) if prior else None)
            target = motion.checkpoint(folder / role, model, init)
            print(f"{role} {init} ({meta['method']})", flush=True)
            if resume and target.with_suffix(".json").exists():
                row = json.loads(target.with_suffix(".json").read_text())
            else:

                def trainer(net, name=meta["method"]):
                    return PhysicsTrainer(net, method) if name == "motion" else Trainer(net, name)

                row = scale.train_scheduled(
                    init,
                    model,
                    target.parent,
                    examples,
                    plan,
                    digest,
                    trainer,
                    meta,
                    factory=lambda seed, case, path=prior: starting_model(seed, case, path),
                )
            scale.verify_row(row, init, model, target, updates=HALF)
            if row["data"] != digest or any(row.get(k) != v for k, v in meta.items()):
                raise ValueError("Different phase, goal, data, schedule or parent checkpoint")
            if role == "world":
                physics_check(scale.load(target, model, "fixed8"), init, model)
        del examples


def training(protocol, folder):
    rows = []
    _, model = study.CASES[protocol.chosen]
    for role, init in product(ROLES, protocol.INITS):
        path = motion.checkpoint(folder / role, model, init)
        record = json.loads(path.with_suffix(".json").read_text())
        timing = json.loads(path.with_suffix(".times.json").read_text())
        scale.verify_row(record, init, model, path, updates=HALF)
        net = scale.load(path, model, "fixed8")
        if role == "world":
            physics_check(net, init, model)
        rows.append({"role": role, "time": timing, **record})
    return rows


def evaluate(protocol, folder, jobs, output, resume):
    """Compute only the additional conditions. Original fits and visits stay in the fresh archive."""
    fits = training(protocol, folder)
    pairs = list(product(PARENTS, protocol.INITS))
    work = {(k, i, j): (protocol, folder, k, i, j, resume) for k, i in pairs for j in protocol.seeds(i)}
    records = transfer_confirm.execute(transfer_confirm.assess, work, jobs)
    runs = [transfer_confirm.join(protocol, k, i, [records[k, i, j] for j in protocol.seeds(i)]) for k, i in pairs]
    raw = {"numpy": np.__version__, **protocol.settings(), "training": fits, "runs": runs}
    output.parent.mkdir(exist_ok=True, parents=True)
    scale.save_json(output, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gpu", "evaluate", "audit"))
    parser.add_argument("--folder", type=Path, default=FOLDER, help="Same folder as the fresh study")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    protocol = nominated()
    args.folder.mkdir(exist_ok=True, parents=True)
    if args.phase == "gpu":
        train(protocol, args.folder, args.resume)
    elif args.phase == "evaluate":
        evaluate(protocol, args.folder, args.jobs, args.output or study.CACHE / "stages.json", args.resume)
    else:
        from . import audit

        audit.run(
            "stages",
            args.jobs,
            args.folder,
            None,
            args.resume,
            False,
            args.output or study.CACHE / "stages-decisions.json",
            protocol,
        )
