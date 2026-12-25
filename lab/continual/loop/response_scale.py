"""One piece of the transfer gap. Change the reported reward while leaving the objective alone."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import product

import numpy as np

from .. import motion_check
from . import archive, cohort, external, statistics, streaming
from .config import MESSAGES
from .rhythm import Rhythm

ROOT = cohort.FOLDER / "feedback"
METHODS = ("direct", "physics", "visible", "changing", "mixed", *MESSAGES)
FEEDBACK = ("positive", "centered", "signed", "muted")
LIVES = 4
TASKS = {"external": external.TASKS, "project": streaming.MAIN}
CYCLES = {"external": external.WINDOWS, "project": 250}


def seeds(i, domain):
    first = {"external": 830000, "project": 831000}[domain] + cohort.FITS.index(i) * LIVES
    return tuple(range(first, first + LIVES))


def signal(values, domain, unit):
    if domain not in TASKS or unit not in FEEDBACK:
        raise ValueError("Unknown feedback convention")
    if unit == "muted":
        return np.zeros_like(values)
    if domain == "external":
        if unit == "positive":
            return values
        return values - 0.5 if unit == "centered" else 2 * values - 1
    if unit == "signed":
        return values
    return values * 0.5 if unit == "centered" else (values + 1) * 0.5


def visit(net, domain, task, starts, delay, unit):
    if delay not in archive.DELAYS:
        raise ValueError("Invalid motor lag")
    with ExitStack() as stack:
        if domain == "external":
            from dm_control import suite

            worlds = []
            for s in starts:
                env = suite.load(*task, task_kwargs={"random": s})
                stack.callback(env.close)
                worlds.append(external.Body(env, s, 0))

            def observe():
                return np.stack([w.x for w in worlds])

            def advance(commands):
                return np.array([w.send(u) for w, u in zip(worlds, commands, strict=True)])
        else:
            worlds = [motion_check.body(task, s) for s in starts]

            def observe():
                return np.stack([w.observation for w in worlds])

            def advance(commands):
                return streaming.move(worlds, commands, 2)

        x = observe()
        driver = Rhythm(net, x.shape[1], worlds[0].motors, starts)
        pending = np.zeros_like(driver.agent.u)
        feedback = np.zeros(len(starts))
        full = np.ones(len(starts), bool)
        commands, scores = [], []
        for _ in range(CYCLES[domain]):
            first = driver.start(x, feedback, requests=full)
            early = advance(pending if delay else first)
            second = driver.middle(observe(), signal(early, domain, unit))
            late = advance(first if delay else second)
            _, feedback = driver.complete(signal(late, domain, unit))
            scores.extend((early, late))
            commands.extend((first, second))
            pending = second
            x = observe()
        return np.stack(scores, 1), np.stack(commands, 1)


def _measure(job):
    case, i, domain, task, d = job
    net = external.source(case, i)[0]
    scores, initial, digests = [], [], []
    for code in FEEDBACK:
        observations, commands = visit(net, domain, task, seeds(i, domain), d, code)
        initial.append(external.fingerprint(commands[:, 0], observations[:, : 1 + int(d > 0)]))
        scores.append(observations.mean(1))
        digests.append(external.fingerprint(commands, observations))
    if len(set(initial)) != 1:
        raise ValueError("Changed the command before any reward arrived")
    return np.stack(scores), initial[0], digests


def path(case, i):
    if case not in METHODS or i not in cohort.FITS:
        raise ValueError("Unknown measurement")
    return ROOT / f"{case}-{i}.npz"


def identity(case, i):
    return {
        "case": case,
        "block": i,
        "checkpoint": external.source(case, i)[1],
        "version": tuple(external.VERSIONS.items()),
        "delays": archive.DELAYS,
        "feedback": FEEDBACK,
        **{d + "_tasks": TASKS[d] for d in TASKS},
        **{d + "_seeds": seeds(i, d) for d in TASKS},
        **{d + "_cycles": CYCLES[d] for d in TASKS},
    }


def check(case, i, rows):
    meta = identity(case, i)
    fields = {d + "_" + k for d in TASKS for k in ("scores", "first", "digest")}
    if set(rows) != set(meta) | fields or any(not np.array_equal(rows[k], v) for k, v in meta.items()):
        raise ValueError("Different tasks, controllers, random draws or clock")
    for d, keys in TASKS.items():
        scores = rows[d + "_scores"]
        lead = (len(keys), len(archive.DELAYS))
        if (
            scores.shape != (*lead, len(FEEDBACK), LIVES)
            or not np.isfinite(scores).all()
            or scores.max() > 1.00001
            or scores.min() < (-0.00001 if d == "external" else -1.00001)
        ):
            raise ValueError("Invalid scalar reward")
        for field, size in (("first", lead), ("digest", (*lead, len(FEEDBACK)))):
            keys = rows[d + "_" + field]
            if keys.shape != size or keys.dtype.kind != "U" or not np.all(np.char.str_len(keys) == 64):
                raise ValueError("Invalid visit hashes")
        if d == "external" and not np.array_equal(scores[:, :, 0] > 0, scores[:, :, 3] > 0):
            raise ValueError("Positive and muted feedback differ before the first positive reward")


def read(case, i):
    with np.load(path(case, i), allow_pickle=False) as data:
        rows = dict(data)
    check(case, i, rows)
    return rows


def collect(pool, case, i, *, resume, replay):
    target = path(case, i)
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        read(case, i)
        return
    original = read(case, i) if replay else None
    data = identity(case, i)
    for d, keys in TASKS.items():
        trials = pool.map(_measure, product([case], [i], [d], keys, archive.DELAYS))
        for field, items in zip(("scores", "first", "digest"), zip(*trials, strict=True), strict=True):
            a = np.asarray(items)
            data[d + "_" + field] = a.reshape(len(keys), len(archive.DELAYS), *a.shape[1:])
    check(case, i, data)
    if replay:
        for k in data:
            np.testing.assert_array_equal(data[k], original[k])
    else:
        archive.output(target, **data)
    print("Replayed" if replay else "Measured", case, i, flush=True)


def validate():
    inventory = {path(k, i) for k, i in product(METHODS, cohort.FITS)}
    if set(ROOT.glob("*.npz")) != inventory:
        raise ValueError("Incomplete reward-scale trials")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summary():
    rows = {k: [read(k, i) for i in cohort.FITS] for k in METHODS}
    report = {}
    for d in TASKS:
        blocks = {}
        for k in METHODS:
            a = np.stack([r[d + "_scores"] for r in rows[k]])
            if d == "external":
                a = external.reduce_tasks(a)
            blocks[k] = a.mean((1, 2, 4))

        def compare(v):
            return statistics.effect(v[:, 2], v[:, 0])

        report[d] = {
            "methods": {
                k: {
                    "means": dict(zip(FEEDBACK, v.mean(0).tolist(), strict=True)),
                    "signed": compare(v),
                    "signal": statistics.effect(v[:, 0 if d == "external" else 2], v[:, 3]),
                }
                for k, v in blocks.items()
            },
            "gaps": {
                a + "-" + b: compare(blocks[a] - blocks[b]) for a, b in (("physics", "direct"), ("changing", "visible"))
            },
        }
    report["contact"] = {}
    for k in METHODS:
        raw = np.stack([r["external_scores"] for r in rows[k]])
        native, silent = raw[..., 0, :], raw[..., 3, :]
        report["contact"][k] = [
            {
                "task": " / ".join(name),
                "count": int(np.count_nonzero(a > 0)),
                "total": int(a.size),
                "native": float(a.mean()),
                "muted": float(b.mean()),
            }
            for name, a, b in zip(external.TASKS, native.swapaxes(0, 1), silent.swapaxes(0, 1), strict=True)
        ]
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    p.add_argument("--cases", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=cohort.FITS)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    external.environment()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for case, i in product(args.cases, args.fits):
            collect(pool, case, i, resume=args.resume, replay=args.replay)
