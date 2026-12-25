"""Matched simulator transfer across frozen controllers, with identical starts and wiring."""

from itertools import product

import numpy as np

from . import archive, cohort, external, unseen


def metadata(suite, i, cases, checkpoints, starts, tasks):
    return {
        "suite": suite,
        "stage": "online",
        "block": i,
        "cases": cases,
        "sources": tuple(archive.digest(file) for file in checkpoints),
        "seeds": starts,
        "tasks": tasks,
        "delays": archive.DELAYS,
        "windows": external.WINDOWS,
        "clock_ms": 40,
        "fields": external.COLUMNS,
        "version": tuple(external.VERSIONS.items()),
        "tapes": external.TAPES,
        **({"interfaces": tuple(unseen.INTERFACES.values())} if suite == "large" else {}),
    }


def dimensions(meta):
    return len(meta["cases"]), len(meta["tasks"]), len(archive.DELAYS), cohort.LIVES


def check(meta, data):
    if set(data) != set(meta) | {"initial", "actions", "values"} or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in meta.items()
    ):
        raise ValueError("Different checkpoint sources, simulator or starting conditions")
    shape = dimensions(meta)
    scores = data["values"]
    if scores.dtype != np.float64 or scores.shape != (*shape, len(external.COLUMNS)) or not np.isfinite(scores).all():
        raise ValueError("Missing or nonfinite visits")
    mean, late, _, peak = np.moveaxis(scores, -1, 0)
    early = 2 * mean - late
    if (
        scores.min() < -1e-8
        or scores.max() > 1 + 1e-8
        or early.min() < -1e-8
        or np.any(peak + 1e-12 < np.maximum(early, late))
    ):
        raise ValueError("Inconsistent rewards or motor effort")
    for field in ("initial", "actions"):
        a = data[field]
        if (
            a.shape != shape
            or a.dtype != np.dtype("U64")
            or not np.all(np.char.str_len(a) == 64)
            or set("".join(a.ravel())) - set("0123456789abcdef")
        ):
            raise ValueError("Invalid visit fingerprints")
    if not np.all(data["initial"] == data["initial"][:1, :, :1]):
        raise ValueError("Initial state or anonymous wires changed across methods or delays")


def read(target, meta):
    with np.load(target, allow_pickle=False) as saved:
        data = dict(saved)
    check(meta, data)
    return data


def measure(pool, target, meta, visit, *, resume, replay):
    suite, i = meta["suite"], meta["block"]
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        read(target, meta)
        return
    original = read(target, meta) if replay else None
    data = dict(meta)
    files = zip(meta["cases"], data["sources"], strict=True)
    jobs = product([i], files, data["tasks"], archive.DELAYS, [data["seeds"]])
    groups = zip(*pool.map(visit, jobs), strict=True)
    for field, visits in zip(("values", "initial", "actions"), groups, strict=True):
        a = np.asarray(visits)
        data[field] = a.reshape(*dimensions(meta)[:3], *a.shape[1:])
    check(meta, data)
    if replay:
        external.compare(original, data)
    else:
        archive.output(target, **data)
    print("Replayed" if replay else "Measured", target.parent.name, suite, i, flush=True)
