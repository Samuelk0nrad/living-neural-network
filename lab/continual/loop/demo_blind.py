"""An exploratory, fixed-file reading of the same two held-out mechanisms."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from . import archive, blind, blind_results
from . import blind_panel as p
from . import demo_selection as choice
from . import demo_training as study

ROOT = study.ROOT / "held-out"
FIELDS = ("values", "initial", "actions")


def path(i):
    if i not in p.FITS:
        raise ValueError("Unknown group of starts")
    return ROOT / f"{i}.npz"


def _identity():
    key = choice.selected_file(verify=True)
    return {
        "panel": p.verify(),
        "selection": archive.digest(choice.LOCK),
        "checkpoint": archive.digest(study.path(key)),
        "case": key,
        "source": p.SOURCE,
    }


def _meta(i, identity):
    return {**identity, "starts": [p.starts(i, b) for b in p.BODIES], "delays": p.DELAYS, "fields": p.FIELDS}


def _trial(job):
    i, b, d, net, sizes = job
    factory = p._factory()

    def make(index, seed):
        body = factory(index, seed)
        if (len(body.observation), body.motors) != sizes:
            raise ValueError("Interface differs from the original panel")
        return body

    return blind.score(make, b, "fixed_demo", net, p.starts(i, b), d, include_active=True)


def check(i, identity, data, original):
    meta = _meta(i, identity)
    if set(data) != meta.keys() | set(FIELDS) or any(
        not np.array_equal(data[k], v) or data[k].dtype != np.asarray(v).dtype for k, v in meta.items()
    ):
        raise ValueError("Wrong demonstration checkpoint or held-out starts")
    p.check_visits(data, 1)
    if not np.array_equal(data["initial"], original["initial"][:1]):
        raise ValueError("Rehearsal and main panel used different bodies")
    if identity["case"] == study.PARENT and i == study.FITS[0]:
        j = p.CASES.index("parent")
        for field in FIELDS:
            np.testing.assert_array_equal(data[field][0], original[field][j])


def read(i, identity):
    with np.load(path(i), allow_pickle=False) as raw:
        data = dict(raw)
    check(i, identity, data, p.read(i, identity["panel"]))
    return data


def collect(pool, i, identity, *, replay, resume):
    if resume and replay:
        raise ValueError("Replay every start")
    if path(i).exists() and not replay:
        if not resume:
            raise FileExistsError(path(i))
        read(i, identity)
        return
    original = p.read(i, identity["panel"])
    key = identity["case"]
    if key != choice.selected_file() or archive.digest(study.path(key)) != identity["checkpoint"]:
        raise ValueError("Only evaluate the fixed demonstration checkpoint")
    net = study.model(key)
    jobs = ((i, b, d, net, tuple(original["sizes"][b])) for b, d in product(p.BODIES, p.DELAYS))
    records = list(pool.map(_trial, jobs))
    data = {k: np.asarray(v) for k, v in _meta(i, identity).items()}
    for field, items in zip(FIELDS, zip(*records, strict=True), strict=True):
        data[field] = np.stack(items).reshape(1, 2, 2, *items[0].shape)
    check(i, identity, data, original)
    if archive.digest(choice.LOCK) != identity["selection"] or archive.digest(p.SEAL) != identity["panel"]:
        raise ValueError("Receipt changed while measuring")
    if replay:
        old = read(i, identity)
        for k, v in data.items():
            np.testing.assert_array_equal(v, old[k])
    else:
        archive.output(path(i), **data)
    print("Replayed" if replay else "Measured", "held-out demonstration", i, flush=True)


def validate():
    identity = _identity()
    files = {path(i) for i in p.FITS}
    if set(ROOT.glob("*.npz")) != files or archive.digest(p.BUNDLE) != p.SOURCE:
        raise ValueError("Incomplete held-out demonstration or altered source")
    for i in p.FITS:
        read(i, identity)
    return {str(k.relative_to(study.cohort.FOLDER)): archive.digest(k) for k in sorted(files)}


def summary():
    identity = _identity()
    rows = np.stack([read(i, identity)["values"][0] for i in p.FITS])
    return [
        {
            "mean": blind_results.aggregate(rows[:, b]),
            "delay": [blind_results.aggregate(rows[:, b, d]) for d in range(len(p.DELAYS))],
        }
        for b in p.BODIES
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Use a positive number of workers")
    identity = _identity()
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in p.FITS:
            collect(pool, i, identity, replay=args.replay, resume=args.resume)


if __name__ == "__main__":
    main()
