"""Paired learning on rewards that sometimes disagree with the apparent goal.

Independently initialize all parents. Four continuations then vary only the
training goals. The controller interface, inference clock and weights per
update stay the same. No training scenario or intervention enters the model.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from ..proposals import spec
from . import (
    archive,
    cohort,
    development,
    guards,
    policy,
    post,
    preference,
    pretraining,
    reference,
    statistics,
    streaming,
)

FITS = tuple(range(201260, 201272))
TREATMENTS = {"visible": 10, "fixed": 11, "changing": 12, "mixed": 13}
LEARNED = ("parent", *TREATMENTS)
CASES = ("rank", *LEARNED)
ROOT = cohort.CACHE / "visits" / "utility"
FILE = cohort.DATA / "utility.npz"
RISK = ("lag", "switch", "goals", "moving", "reversal")
CABLES = 32
TESTS = {
    "changing-visible": ("reversal", "changing", "visible"),
    "changing-fixed": ("reversal", "changing", "fixed"),
    "changing-rank": ("reversal", "changing", "rank"),
    "mixed-visible": ("reversal", "mixed", "visible"),
    "feedback": ("advantage", "changing", "visible"),
    "cable": ("cable", "changing", "visible"),
}


def schedule(case, i):
    return replace(
        post.schedule(i),
        variety=TREATMENTS[case],
        lr=0.0004,
        batch=64,
        steps=80,
        stream=201750 + FITS.index(i),
        layouts="4x2,2x2,5x1,6x3,8x2,4x2,3x3,2x2",
    )


def seeds(i):
    start = 460000 + cohort.LIVES * FITS.index(i)
    return list(range(start, start + cohort.LIVES))


def path(case, i):
    if case == "parent":
        return post.path("physics", i)
    if case not in TREATMENTS:
        raise ValueError("Unexpected learning treatment")
    return cohort.MODELS / f"utility-{case}-{i}.npz"


def rank(i):
    return cohort.RANKS[FITS.index(i)]


def identity(case, i):
    if case == "rank":
        return spec.rank(rank(i))[1]
    return archive.digest(path(case, i))


def model(case, i, *, file=None):
    if case == "rank":
        return spec.rank(rank(i))[0]
    if case == "parent":
        return post.check(path(case, i), "physics", i)
    net, meta = policy.load(file or path(case, i))
    parent = meta.get("source", {})
    if (
        meta["recipe"] != asdict(schedule(case, i))
        or meta["step"] != 3072
        or net.count != 101640
        or not np.isfinite(meta["history"]).all()
        or meta["history"][-1][0] != 3072
        or parent.get("sha256") != identity("parent", i)
        or parent.get("seed") != i
        or parent.get("step") != 3072
    ):
        raise ValueError("Wrong source, architecture or schedule for the preference study")
    return net


def fit(i, resume, stages=LEARNED):
    import torch

    from . import train

    if "parent" in stages:
        pretraining.fit(i, resume)
        pretraining.export(i)
        post.fit("physics", i, resume)
    model("parent", i)
    for k in stages:
        if k == "parent":
            continue
        folder = cohort.TRAIN / f"utility-{k}-{i}"
        src = folder / "step-3072.npz"
        if not resume or not src.exists():
            train.fit(schedule(k, i), folder, report=512, initial=path("parent", i), resume=resume)
            torch.cuda.empty_cache()
        model(k, i, file=src)
        development.copy_once(src, path(k, i))
        print("Completed preference fit", k, i, flush=True)
    print("Completed preference block", i, *stages, flush=True)


def native(net, case, i, body, delay):
    starts = seeds(i)
    if case == "rank":
        return np.array([reference.control("rank", rank(i), body, delay, s) for s in starts])
    values, _ = streaming.rollout(net, body, starts, delay, schedule=np.full((250, len(starts)), 2, np.uint8))
    return values[:, : len(archive.RESULTS)]


def other(net, case, s):
    kind = "rank" if case == "rank" else "full"
    lag, flip, goals, move = guards.trials(net, kind, s)
    reversal = np.stack([preference.reversed_feedback(net, kind, s, f) for f in guards.ring.FAMILIES])
    if not np.array_equal(reversal[:, 0, -1], goals[:, guards.GOALS.index("reversal")]):
        raise ValueError("The matched goal experiment changed the reference trajectory")
    out = dict(zip(RISK, (lag, flip, goals, move, reversal), strict=True))
    if case != "rank":
        out["cable"] = preference.hidden(net, s + 1000, count=CABLES)
    return out


def entry(k, i, b, d):
    folder = ROOT / k / str(i)
    common = {"source": identity(k, i), "case": k, "init": i}
    if b is None:
        if d not in seeds(i):
            raise ValueError("Unexpected goal visit")
        return folder / f"guard-{d}.npz", dict(**common, seed=d)
    return folder / f"{b}-{d}.npz", dict(**common, body=b, delay=d, starts=seeds(i))


def load(k, i, b, d):
    file, labels = entry(k, i, b, d)
    keys = ("values",) if b is not None else (RISK if k == "rank" else (*RISK, "cable"))
    with np.load(file, allow_pickle=False) as t:
        if set(t) != set(labels) | set(keys) or any(not np.array_equal(t[name], v) for name, v in labels.items()):
            raise ValueError("Unexpected preference visit")
        return {key: t[key] for key in keys}


def measure(job):
    k, i, b, d, resume = job
    file, labels = entry(k, i, b, d)
    if resume and file.exists():
        load(k, i, b, d)
        return
    net = model(k, i)
    data = other(net, k, d) if b is None else {"values": native(net, k, i, b, d)}
    archive.output(file, **labels, **data)


def collect(fits, jobs, resume, cases=CASES):
    tasks = [(k, i, None, s, resume) for k, i in product(cases, fits) for s in seeds(i)]
    tasks.extend((*t, resume) for t in product(cases, fits, archive.BODIES, archive.DELAYS))
    with ProcessPoolExecutor(jobs) as pool:
        for index, task in enumerate(as_completed([pool.submit(measure, j) for j in tasks]), 1):
            task.result()
            if index % 60 == 0 or index == len(tasks):
                print("Preference visits", index, len(tasks), flush=True)
    if tuple(fits) == FITS and tuple(cases) == CASES:
        assemble()


def metadata():
    return {
        "cases": CASES,
        "trained": LEARNED,
        "fits": FITS,
        "starts": [seeds(i) for i in FITS],
        "ranks": cohort.RANKS,
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "fields": archive.RESULTS,
        "primary": streaming.MAIN,
        "motors": guards.motor_switch.BODIES,
        "wire": guards.SWITCH,
        "families": guards.ring.FAMILIES,
        "objectives": guards.GOALS,
        "lag_fields": guards.LAG,
        "scenarios": guards.SCENARIOS,
        "windows": preference.WINDOWS,
        "feedback": preference.FEEDBACK,
        "cables": np.array([seeds(i) for i in FITS]) + 1000,
        "sources": [[identity(k, i) for i in FITS] for k in CASES],
    }


def assemble():
    rows = [load(*t)["values"] for t in product(CASES, FITS, archive.BODIES, archive.DELAYS)]
    scores = np.stack(rows).reshape(len(CASES), len(FITS), len(archive.BODIES), 2, cohort.LIVES, len(archive.RESULTS))
    risks = [load(k, i, None, s) for k, i in product(CASES, FITS) for s in seeds(i)]
    data = {"values": scores, **metadata()}
    for key in (*RISK, "cable"):
        a = np.stack([r[key] for r in risks if key in r])
        data[key] = a.reshape(-1, len(FITS), cohort.LIVES, *a.shape[1:])
    validate(data)
    archive.output(FILE, **data)


def validate(data):
    expected = metadata()
    prefix = (len(CASES), len(FITS), cohort.LIVES)
    families = len(guards.ring.FAMILIES)
    shapes = {
        "values": (*prefix[:2], len(archive.BODIES), 2, cohort.LIVES, len(archive.RESULTS)),
        "lag": (*prefix, 2, len(streaming.MAIN), 4),
        "switch": (*prefix, len(guards.motor_switch.BODIES), 4),
        "goals": (*prefix, families, 4),
        "moving": (*prefix, 2),
        "reversal": (*prefix, families, 2, 3),
        "cable": (len(LEARNED), *prefix[1:], 2, CABLES, 3),
    }
    if (
        set(data) != set(expected) | set(shapes)
        or any(not np.array_equal(data[k], v) for k, v in expected.items())
        or any(data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in shapes.items())
    ):
        raise ValueError("Check preference metadata and axes")
    for x in (data["values"], data["lag"]):
        if np.max(abs(x[..., :3])) > 1.00001 or (x[..., 3] < 0).any() or (x[..., 3] % 1).any():
            raise ValueError("Invalid physical rewards or failures")
    if (
        np.min(data["values"][..., 4]) < 0
        or np.max(data["values"][..., 4]) > 1.00001
        or any(np.max(abs(data[k])) > 1.00001 for k in ("switch", "goals", "moving", "reversal", "cable"))
        or not np.array_equal(data["reversal"][..., 0, 0], data["reversal"][..., 1, 0])
        or not np.array_equal(data["reversal"][..., 0, 2], data["goals"][..., guards.GOALS.index("reversal")])
        or not np.array_equal(data["cable"][..., 0, :, 0], data["cable"][..., 1, :, 0])
    ):
        raise ValueError("Invalid outcomes or unmatched preference tests")


def examples(path=FILE):
    """Recreate the first pair for every condition. Check all three archived means."""
    i = FITS[0]
    seed = seeds(i)[0]
    with np.load(path, allow_pickle=False) as t:
        expected = t["reversal"][:, 0, 0]
    rows = {family: {} for family in guards.ring.FAMILIES}
    for j, key in enumerate(CASES):
        net = model(key, i)
        for f, family in enumerate(guards.ring.FAMILIES):
            x = preference.reversal_traces(net, key, seed, family)
            if not np.allclose(preference.windows(x), expected[j, f], rtol=0.0, atol=1.0e-12):
                raise ValueError("The dashboard trace disagrees with its recorded outcome")
            rows[family][key] = x.reshape(2, 100, 10).mean(-1).round(6).tolist()
    return {"series": rows, "seed": seed, "init": i, "rank": rank(i), "step_ms": 200}


def summary(path=FILE):
    with np.load(path, allow_pickle=False) as t:
        data = dict(t)
    validate(data)
    rows = dict(zip(CASES, data["values"], strict=True))
    signals = guards.signals(CASES, rows, *(data[k] for k in RISK[:-1]))
    reversal = data["reversal"].mean((2, 3))
    cable = data["cable"].mean((2, 4))

    def scores(a, keys):
        return dict(zip(keys, a, strict=True))

    means = {
        "reversal": scores(reversal[:, :, 0, 2], CASES),
        "advantage": scores(reversal[:, :, 0, 2] - reversal[:, :, 1, 2], CASES),
        "cable": scores(cable[:, :, 0, 2], LEARNED),
    }
    tests = statistics.family({name: statistics.effect(means[m][a], means[m][b]) for name, (m, a, b) in TESTS.items()})

    def windows(array, keys):
        out = {}
        for key, x in scores(array, keys).items():
            on, old = x.mean(0)
            out[key] = {
                k: dict(zip(preference.WINDOWS, row.tolist(), strict=True))
                for k, row in zip((*preference.FEEDBACK, "difference"), (on, old, on - old), strict=True)
            }
        return out

    def contrast(x, y):
        return statistics.effect(statistics.endpoint(rows[x]), statistics.endpoint(rows[y]))

    records = statistics.describe(rows)
    return {
        "records": records,
        "tests": tests,
        # A separate retrospective check of every file family against Rank.
        # It never changes the six planned tests on hidden preferences.
        "ordinary": statistics.family({k: records[k]["all"] for k in LEARNED}),
        "guards": statistics.safety(rows, signals, LEARNED),
        "reversal": windows(reversal, CASES),
        "cable": windows(cable, LEARNED),
        "goals": {k: {g: float(signals[k][g].mean()) for g in guards.GOALS} for k in CASES},
        "parent": {k: contrast(k, "parent") for k in TREATMENTS},
        "visible": {k: contrast(k, "visible") for k in ("fixed", "changing", "mixed")},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    choose = p.add_mutually_exclusive_group(required=True)
    choose.add_argument("--train", action="store_true")
    choose.add_argument("--evaluate", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--fits", nargs="+", type=int, choices=FITS, default=list(FITS))
    p.add_argument("--cases", nargs="+", choices=CASES)
    a = p.parse_args()
    default = LEARNED if a.train else CASES
    cases = a.cases or default
    if len(set(a.fits)) != len(a.fits) or len(set(cases)) != len(cases) or a.jobs < 1 or a.train and "rank" in cases:
        p.error("Expected unique blocks, valid cases and a positive worker count")
    if a.train:
        for i in a.fits:
            fit(i, a.resume, cases)
    else:
        collect(a.fits, a.jobs, a.resume, cases)
