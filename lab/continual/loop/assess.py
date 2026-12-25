"""Calibrate immediate predictions at their trained horizon, before seeing any outcome."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product

import numpy as np

from .. import motion_check
from ..proposals.spec import MAIN
from . import archive, cohort, post
from . import confidence as cf
from .compute import move
from .rhythm import Rhythm

CACHE = cohort.CACHE / "visits" / "assess"
STUDIES = ("cohort", *post.CASES, "physics-full", "direct-full", "cohort-full")


def audit(net, body, seeds, delay, *, checks=cf.CHECKS, full=False):
    """Match the exact Stream visit, with private single-command interventions.

    At 40 ms motor delay every new command has zero effect in the first
    40 ms. A forecast then refers to motion already in flight.
    """
    if delay not in archive.DELAYS:
        raise ValueError("Invalid motor delay")
    worlds = [motion_check.body(body, s) for s in seeds]
    driver = Rhythm(net, len(worlds[0].observation), worlds[0].motors, seeds)
    agent = driver.agent
    pending = np.zeros_like(agent.u)
    rng = [np.random.default_rng([s, 120329]) for s in seeds]
    records, options, calls = [], [], []
    reward = np.zeros(len(seeds))
    for t in range(checks[-1] + 1):
        x = np.stack([w.observation for w in worlds])
        first = driver.start(x, reward, requests=np.ones(len(seeds), bool) if full else None)
        if t in checks:
            delta, estimate, error = agent.forecast(first)
            alternatives = np.stack(
                [g.uniform(-1, 1, (cf.ALTERNATIVES, w.motors)) for g, w in zip(rng, worlds, strict=True)], 1
            )
            alternatives = alternatives.astype(np.float32)
            expected = [agent.forecast(a)[1] for a in alternatives]
            measured = [move(deepcopy(worlds), pending if delay else a, 2) for a in alternatives]
            options.append(np.stack((expected, measured), -1).transpose(1, 0, 2))
        early = move(worlds, pending if delay else first, 2)
        mid = np.stack([w.observation for w in worlds])
        second = driver.middle(mid, early)
        if t in checks:
            change = mid - x
            records.append(
                np.stack(
                    (
                        reward,
                        driver.predicted,
                        driver.win,
                        agent.calls,
                        driver.probability,
                        estimate,
                        error,
                        early,
                        np.abs(change - delta).mean(1),
                        np.abs(change).mean(1),
                    ),
                    -1,
                )
            )
        late = move(worlds, first if delay else second, 2)
        pending = second
        _, reward = driver.complete(late)
        calls.append(agent.calls)
    return np.stack(records, 1), np.stack(options, 1), np.stack(calls)


def location(init, b, d, study):
    root = CACHE if study == "cohort" else CACHE / study
    return root / f"{init}-{b}-{d}.npz"


def source(init, study):
    study = study.removesuffix("-full")
    if study == "cohort":
        return archive.location("stream", init), list(cohort.seeds(init))
    if study not in post.CASES:
        raise ValueError("Invalid self-assessment study")
    return post.path(study, init), post.seeds(init)


def read_block(init, b, d, study):
    checkpoint, seeds = source(init, study)
    with np.load(location(init, b, d, study), allow_pickle=False) as data:
        if (
            data["source"] != archive.digest(checkpoint)
            or data["body"] != b
            or data["delay"] != d
            or not np.array_equal(data["seeds"], seeds)
        ):
            raise ValueError("Calibration block has a different source")
        return data["records"], data["alternatives"], data["calls"]


def measure(job):
    init, b, d, study, resume = job
    path = location(init, b, d, study)
    if resume and path.exists():
        read_block(init, b, d, study)
        return
    checkpoint, seeds = source(init, study)
    case = study.removesuffix("-full")
    net = archive.checkpoint("stream", init) if case == "cohort" else post.check(checkpoint, case, init)
    records, alternatives, calls = audit(net, b, seeds, d, full=study.endswith("-full"))
    archive.output(
        path,
        records=records,
        alternatives=alternatives,
        calls=calls,
        seeds=seeds,
        source=archive.digest(checkpoint),
        body=b,
        delay=d,
    )


def axes(study):
    points = [source(i, study) for i in cohort.FITS]
    return {
        "fits": cohort.FITS,
        "bodies": MAIN,
        "delays": archive.DELAYS,
        "seeds": [s for _, s in points],
        "checks": cf.CHECKS,
        "fields": cf.FIELDS,
        "alternatives": cf.TRIALS,
        "sources": [archive.digest(file) for file, _ in points],
    }


def filename(study):
    return "estimates.npz" if study == "cohort" else f"estimates-{study}.npz"


def collect(fits=cohort.FITS, jobs=12, resume=False, study="cohort"):
    tasks = list(product(fits, MAIN, archive.DELAYS, (study,), (resume,)))
    tasks.sort(key=lambda t: t[1] != "quad")
    with ProcessPoolExecutor(jobs) as pool:
        list(pool.map(measure, tasks))
    if tuple(fits) != cohort.FITS:
        return
    rows = [read_block(*j, study) for j in product(fits, MAIN, archive.DELAYS)]
    shape = (len(fits), len(MAIN), len(archive.DELAYS))
    records, options, calls = (x.reshape(*shape, *x.shape[1:]) for x in map(np.stack, zip(*rows, strict=True)))
    archive.output(cohort.DATA / filename(study), records=records, options=options, calls=calls, **axes(study))


def read(folder=cohort.DATA, *, study="cohort"):
    expected = axes(study)
    shape = (len(cohort.FITS), len(MAIN), 2, cohort.LIVES, len(cf.CHECKS))
    case = study.removesuffix("-full")
    record = "stream.npz" if case == "cohort" else "post.npz"
    with (
        np.load(folder / filename(study), allow_pickle=False) as data,
        np.load(folder / record, allow_pickle=False) as raw,
    ):
        budget = raw["budget"] if case == "cohort" else raw["calls"][post.CASES.index(case)]
        if study.endswith("-full"):
            budget = np.full_like(budget, 2)
        records, options = data["records"], data["options"]
        if (
            any(not np.array_equal(data[k], v) for k, v in expected.items())
            or not np.array_equal(data["calls"], budget[:, : len(MAIN), :, : cf.CHECKS[-1] + 1])
            or records.shape != (*shape, len(cf.FIELDS))
            or options.shape != (*shape, cf.ALTERNATIVES, 2)
            or not (np.isfinite(records).all() and np.isfinite(options).all())
            or not np.array_equal(records[..., 3], np.swapaxes(data["calls"][..., cf.CHECKS, :], -1, -2))
            or not np.all(options[:, :, 1, ..., 1] == records[:, :, 1, ..., 7, None])
            or (np.abs(options[..., 1]) > 1.00001).any()
            or (np.abs(records[..., 7]) > 1.00001).any()
            or (records[..., 2] < 0).any()
            or (records[..., 2] > 1).any()
            or (records[..., 6] < 0).any()
        ):
            raise ValueError("Invalid forecasts, measurement interval or live-call schedule")
    return records, options


def metrics(records, options):
    stats = cf.metrics(records, options)
    delta = records[..., 7, None] - options[..., 1]
    y = 0.5 + 0.5 * np.sign(delta)
    stats["ties"] = (delta == 0).mean(-1)
    stats["chance_brier"] = ((0.5 - y) ** 2).mean(-1)
    # A stronger constant benchmark uses only other fits, including their
    # matched distribution of timings. Only the leading axis identifies fits.
    if len(records) >= 2:
        rate = stats["wins"].mean(tuple(range(1, stats["wins"].ndim)))
        rate = (rate.sum() - rate) / (len(rate) - 1)
        stats["rate_brier"] = ((rate.reshape(-1, *([1] * (y.ndim - 1))) - y) ** 2).mean(-1)
    if records.ndim == 5 and len(records) >= 2:
        # Input here is one delay at a time: fit, body, start, check, field.
        # Body identities are available only to the evaluator.
        body = stats["wins"].mean((2, 3))
        other = (body.sum(0) - body) / (len(records) - 1)
        stats["body_brier"] = ((other[:, :, None, None, None] - y) ** 2).mean(-1)

        # Exact expected increase in squared error from randomly permuting
        # estimates across starts at the same fit, body and time. De-mean
        # both factors so singleton groups contribute exactly zero.
        def centered(a):
            return a - a.mean(2, keepdims=True)

        stats["shuffle_cost"] = 2 * centered(records[..., 2]) * centered(stats["wins"])
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=STUDIES, default="cohort")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    args = p.parse_args()
    if args.collect:
        collect(args.fits, args.jobs, args.resume, args.study)
    if tuple(args.fits) == cohort.FITS:
        x, y = read(study=args.study)
        for d in range(2):
            stats = metrics(x[:, :, d], y[:, :, d])
            print(archive.DELAYS[d], {k: round(float(v.mean()), 6) for k, v in stats.items()})
