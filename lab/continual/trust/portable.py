"""Run any saved Round 10 controller from numeric archives on a CPU-only checkout."""

import argparse
import hashlib
import io
import json
from functools import partial
from itertools import product

import numpy as np

from .. import control_selection, latency_check, motion_check
from ..adaptation import deployment, model
from . import archive, choices, replication, scoring, spec

BASES = archive.DATA / "bases.npz"


def cohort(init):
    if init in spec.FITS:
        return archive.PRIMARY, ""
    if init in replication.P.INITS:
        return replication.P, "repeat-"
    raise ValueError("No such Round 10 fit")


def checkpoint(init, role):
    p, _ = cohort(init)
    if role not in p.gpu:
        raise ValueError("No such model in this cohort")
    stem = f"{init}/{role}/"
    with np.load(BASES, allow_pickle=False) as raw:
        params = {name.removeprefix(stem): raw[name] for name in raw.files if name.startswith(stem)}
    data = io.BytesIO()
    np.savez(data, **params)
    fingerprint = hashlib.sha256(data.getvalue()).hexdigest()
    data.seek(0)
    return model.load(data, role), fingerprint


def publish():
    params = {}
    for p, folder in ((archive.PRIMARY, spec.CACHE), (replication.P, replication.CACHE)):
        for i, role in product(p.INITS, p.gpu):
            net, digest = spec.base(i, role) if p is archive.PRIMARY else replication.base(i)
            f = model.path(folder / "base", role, i)
            tensors = archive.arrays(f)
            if archive.identity(tensors) != digest or len(tensors) != len(net.weights) + 1:
                raise ValueError("Different source checkpoint")
            params.update({f"{i}/{role}/{key}": values for key, values in tensors.items()})
    tmp = BASES.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **params)
    tmp.replace(BASES)
    for p in (archive.PRIMARY, replication.P):
        for i, role in product(p.INITS, p.gpu):
            base = spec.base(i, role) if p is archive.PRIMARY else replication.base(i)
            if checkpoint(i, role)[1] != base[1]:
                raise ValueError("Serialized model changed")


def load(init, case):
    p, tag = cohort(init)
    if case not in p.PRIMARY:
        raise ValueError("Unregistered method for this fit")
    paths = archive.paths(tag)
    doc = archive.read_json(paths["training"])
    role = "fit-cross" if case == "fit-cross" else "original"
    net, digest = checkpoint(init, role)
    (base,) = [r for r in doc["base"] if (r["init"], r["role"]) == (init, role)]
    if digest != base["sha256"]:
        raise ValueError("Wrong pretrained network")
    if case in ("original", "fit-cross"):
        return net, digest
    if case == "prior":
        return deployment.configure(net, "prior"), digest
    if case == "recent":
        return scoring.Controller(net, scoring.Rule(case, {})), digest
    stem = f"{init}/{case}/"
    with np.load(paths["weights"], allow_pickle=False) as f:
        params = {k.removeprefix(stem): f[k] for k in f.files if k.startswith(stem)}
    (row,) = [r for r in doc["post"] if (r["init"], r["case"]) == (init, case)]
    if (
        not params
        or not all(np.isfinite(a).all() for a in params.values())
        or (archive.identity(params), digest) != (row["sha256"], row["base"])
    ):
        raise ValueError("Wrong post-training weights")
    rule = replication.Rank(case, params) if tag else scoring.Rule(case, params)
    return scoring.Controller(net, rule), scoring.key(digest, case, row["sha256"])


def verify(init, case, name, condition, seed=None):
    """Repeat one scheduled 20-second visit from the simulator start, with no training caches."""
    p, tag = cohort(init)
    if seed is None:
        seed = p.seeds(init)[0]
    if seed not in p.seeds(init) or name not in p.BODIES or condition not in p.DELAYS:
        raise ValueError("Choose a recorded start, body and timing")
    net, digest = load(init, case)
    runs = archive.read_json(archive.paths(tag)["visits"])["runs"]
    (row,) = [r for r in runs if (r["init"], r["case"]) == (init, case)]
    (expected,) = [r for r in row[condition] if (r["seed"], r["body"]) == (seed, name)]
    if row["sha256"] != digest or tuple(row["recipe"]) != p.CASES[case]:
        raise ValueError("Wrong recorded controller")
    _, ticks, _, mode = p.CASES[case]
    actual = latency_check.rollout(
        net,
        motion_check.body(name, seed),
        name,
        seed,
        condition,
        ticks,
        transform=partial(control_selection.transform, mode=mode),
    )
    if actual != expected:
        raise ValueError(f"Visit differs from archive. Expected {expected}, observed {actual}")
    return actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Package all 36 newly trained bases")
    parser.add_argument("--init", type=int, default=spec.FITS[0])
    parser.add_argument("--case", default="relative-regret")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--body", choices=choices.BODIES, default="cartpole")
    parser.add_argument("--condition", choices=archive.PRIMARY.DELAYS, default="trials")
    args = parser.parse_args()
    if args.publish:
        publish()
    else:
        print(json.dumps(verify(args.init, args.case, args.body, args.condition, args.seed), indent=2))
