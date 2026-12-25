"""Portable checkpoints, identity checks and validated simulator measurements."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..proposals import spec
from . import cohort, policy, streaming

REFERENCE = ("rank", "rank40", "fit460", "idle")
BODIES = spec.BODIES
DELAYS = (0, 40)
RESULTS = ("mean", "early", "late", "crashes", "power")
CASES = {"controls": REFERENCE, "single": ("single",), "stream": streaming.METHODS}


def trials(part="all"):
    """Names of the measurements required for a complete paired comparison."""
    from . import allocation, assess, exchange, guards

    timing = {allocation.DATA.name, exchange.FILE.name}
    control = {
        *(f"{key}.npz" for key in CASES),
        "post.npz",
        "pretraining.npz",
        "retention.npz",
        *(f"guards-{key}.npz" for key in guards.CASES),
        *(assess.filename(k) for k in assess.STUDIES),
    }
    goals = {"utility.npz"}
    return {"all": control | timing | goals, "control": control, "timing": timing, "goals": goals}[part]


MANIFEST = cohort.MODELS / "index.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def output(path, **data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(stream, **data)
    path.with_suffix(".part").replace(path)


def location(name, init, root=cohort.MODELS):
    if name not in cohort.STEPS or init not in cohort.FITS:
        raise ValueError("Unregistered fit")
    return root / f"{name}-{init}.npz"


def confirm(path, name, init, source=None):
    net, meta = policy.load(path)
    if (
        meta["recipe"] != asdict(cohort.recipe(name, init))
        or meta["step"] != cohort.STEPS[name]
        or net.count != 101640
        or not np.isfinite(meta["history"]).all()
        or meta["history"][-1][0] != meta["step"]
    ):
        raise ValueError("Checkpoint does not match the confirmed training recipe")
    if meta.get("source", {}).get("sha256") != source:
        raise ValueError("Different initial weights")
    return net


def source(name, init, root):
    predecessor = cohort.SOURCES[name]
    return None if predecessor is None else digest(location(predecessor, init, root))


def export(names, inits, *, root=cohort.MODELS, training=cohort.TRAIN):
    root.mkdir(exist_ok=True, parents=True)
    manifest = root / "index.json"
    files = json.loads(manifest.read_text()) if manifest.exists() else {}
    for init in inits:
        for name in names:
            src = cohort.path(name, init, training)
            dst = location(name, init, root)
            confirm(src, name, init, source(name, init, root))
            sha = digest(src)
            if dst.name in files and files[dst.name] != sha:
                raise ValueError(f"Refusing to overwrite an existing fit with different weights {dst.name}")
            if not dst.exists() or digest(dst) != sha:
                dst.with_suffix(".part").write_bytes(src.read_bytes())
                dst.with_suffix(".part").replace(dst)
            files[dst.name] = sha
    manifest.with_suffix(".part").write_text(json.dumps(files, sort_keys=True, indent=2) + "\n")
    manifest.with_suffix(".part").replace(manifest)


def checkpoint(name, init, root=cohort.MODELS):
    path = location(name, init, root)
    if json.loads((root / "index.json").read_text())[path.name] != digest(path):
        raise ValueError("Unrecognized checkpoint file")
    return confirm(path, name, init, source(name, init, root))


def identities(kind, init, root=cohort.MODELS):
    if kind == "controls":
        from ...watch.experiment import MODELS
        from ..trust.installed import DEFAULT, HASHES

        rank = spec.rank(cohort.RANKS[cohort.FITS.index(init)])[1]
        default = digest(MODELS["candidate"].path)
        if default != HASHES[DEFAULT]:
            raise ValueError("The reference is no longer the installed Fit 460 file")
        return [rank, rank, default, "passive"]
    return [digest(location(kind, init, root))] * len(CASES[kind])


def metadata(kind, root=cohort.MODELS):
    return {
        "names": np.array(CASES[kind]),
        "bodies": np.array(BODIES),
        "delays": np.array(DELAYS),
        "seeds": np.array([list(cohort.seeds(i)) for i in cohort.FITS]),
        "fits": np.array(cohort.FITS),
        "fields": np.array(streaming.FIELDS if kind == "stream" else RESULTS),
        "sources": np.array([identities(kind, i, root) for i in cohort.FITS]),
    }


def validate(kind, data, root=cohort.MODELS):
    expected = metadata(kind, root)
    if any(not np.array_equal(data.get(k), v) for k, v in expected.items()):
        raise ValueError("Changed fits, comparator, timings, fields or body allocation")
    shape = (len(CASES[kind]), len(cohort.FITS), len(BODIES), len(DELAYS), cohort.LIVES, len(expected["fields"]))
    x = data["values"]
    if (
        x.shape != shape
        or not np.isfinite(x).all()
        or (abs(x[..., :3]) > 1.00001).any()
        or (x[..., 3] < 0).any()
        or (x[..., 3] % 1).any()
        or (x[..., 4] < 0).any()
        or (x[..., 4] > 1.00001).any()
    ):
        raise ValueError("Invalid native visit data")
    if kind == "stream":
        schedule = data["budget"]
        if schedule.shape != (*shape[1:4], 250, cohort.LIVES) or not np.isin(schedule, [1, 2]).all():
            raise ValueError("Invalid neural call records")
        if (x[..., 6] < 0).any() or (x[..., 6] > 1).any() or (x[..., 7] < 0).any() or (x[..., 7] > 2).any():
            raise ValueError("Invalid request or revision")
        for name, row in zip(CASES[kind], x, strict=True):
            target = {"once": 1, "twice": 2}.get(name, schedule.mean(-2))
            if not (row[..., 5] == target).all():
                raise ValueError("Mismatched call budgets")
    return x


def read(kind, folder=cohort.DATA, root=cohort.MODELS):
    with np.load(folder / f"{kind}.npz", allow_pickle=False) as data:
        return validate(kind, data, root)
