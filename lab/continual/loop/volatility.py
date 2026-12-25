"""Vary only how frequently hidden goals can change. Probe the value of retaining recurrent state."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from .. import goals, worlds
from . import archive, cohort, development, policy, post, statistics, streaming, utility
from .rhythm import Rhythm

FITS = utility.FITS
TRAIN = {"single": 14, "hazard": 15}
CASES = ("parent", "fixed", "changing", *TRAIN)
ROOT = cohort.FOLDER / "volatility"
FAMILIES = (*worlds.FAMILIES, worlds.HOLDOUT)
SCENARIOS = ("early", "stable", "reversal", "redraw", "settled", "repeated")
MEMORY = ("intact", "erased")
FIELDS = ("prior", "onset", "following", "first", "next", "mean")
EVENTS = (40, 125, 250)
WINDOW = 50
REPORT = 512


def schedule(case, i):
    if case not in TRAIN or i not in FITS:
        raise ValueError("Unregistered volatility treatment")
    return replace(utility.schedule("changing", i), variety=TRAIN[case], stream=810000 + i)


def path(case, i):
    if case not in CASES or i not in FITS:
        raise ValueError("Unregistered volatility model")
    return ROOT / "models" / f"{case}-{i}.npz" if case in TRAIN else utility.path(case, i)


def model(case, i, *, file=None):
    location = path(case, i)
    if case not in TRAIN:
        return utility.model(case, i)
    cfg = schedule(case, i)
    net, info = policy.load(file or location)
    source = {"sha256": archive.digest(path("parent", i)), "seed": i, "step": post.schedule(i).updates}
    rows = np.asarray(info["history"])
    if (
        info["recipe"] != asdict(cfg)
        or info["step"] != cfg.updates
        or info.get("source") != source
        or rows.shape != (cfg.updates // REPORT, 7)
        or not np.isfinite(rows).all()
        or not np.array_equal(rows[:, 0], np.arange(REPORT, cfg.updates + 1, REPORT))
    ):
        raise ValueError("Wrong volatility checkpoint, history or parent")
    return net


def fit(case, i, *, resume):
    """Share the archived goal parents. Only the two new training streams run here."""
    dst = path(case, i)
    if case not in TRAIN:
        model(case, i)
        return
    model("parent", i)
    if resume and dst.is_file():
        model(case, i)
        return
    folder = cohort.TRAIN / f"volatility-{case}-{i}"
    if not resume and (dst.exists() or folder.exists()):
        raise ValueError("Existing volatility checkpoint or recovery state. Use --resume.")
    cfg = schedule(case, i)
    src = folder / f"step-{cfg.updates}.npz"
    if not src.is_file():
        import torch

        from . import train

        train.fit(cfg, folder, report=REPORT, initial=path("parent", i), resume=resume)
        torch.cuda.empty_cache()
    model(case, i, file=src)
    development.copy_once(src, dst)
    model(case, i)
    print("Verified volatility fit", case, i, flush=True)


def seeds(i):
    start = 620000 + cohort.LIVES * FITS.index(i)
    return list(range(start, start + cohort.LIVES))


def hidden_seeds(i, family):
    index = FITS.index(i) * len(FAMILIES) + FAMILIES.index(family)
    first = 622000 + cohort.LIVES * index
    return 621000 + index, list(range(first, first + cohort.LIVES))


def hidden(net, family, seed, starts, delay, *, events=EVENTS, window=WINDOW):
    """Only feedback changes. The first possible reaction is one packet later, plus any actuator delay."""
    early, first_change, late = events
    if not (1 <= early < first_change < late and window >= 1 and len(starts)) or delay not in archive.DELAYS:
        raise ValueError("Invalid change times, starts or delay")
    n = len(starts)
    rng = np.random.default_rng(seed)
    template = worlds.Batch(rng, n, family=family, sensors=5, motors=3, ticks=2)
    a = rng.choice([-0.45, 0.45], (n, 2))
    b, c = rng.uniform(-0.72, 0.72, (2, n, 2))
    every = np.ones(n, bool)
    indices = np.arange(n)

    def advance(state, t, target):
        body, driver, pending, r = state
        x = body.observation
        u = driver.middle(x, r) if t % 2 else driver.start(x, r, requests=every)
        body.step(pending if delay else u)
        return body, driver, u, goals._score(body.observation, target)

    def assess(state, t, prior, target):
        # The command crossing this boundary was already issued. Clone the
        # entire history before the first receipt of feedback on the new goal.
        body, driver, pending, _ = state
        onset = goals._score(body.observation, target)
        outcomes = []
        for memory in MEMORY:
            fork = deepcopy(driver)
            if memory == "erased":
                fork.agent.h.fill(0)
            branch = body.fork(indices), fork, pending.copy(), onset.copy()
            trace = [onset]
            for step in range(t + 1, t + 2 * window):
                branch = advance(branch, step, target)
                trace.append(branch[-1])
            scores = np.stack(trace)
            outcomes.append(
                np.stack(
                    (prior, onset, scores[1], scores[:window].mean(0), scores[window:].mean(0), scores.mean(0)), -1
                )
            )
        return np.stack(outcomes)

    rows = []
    for repeated in (False, True):
        state = template.fork(indices), Rhythm(net, 5, 3, starts), np.zeros((n, 3)), np.zeros(n)
        for t in range(late + 1):
            prior = state[-1]
            state = advance(state, t, c if repeated and t < first_change else a)
            if not repeated and t == early:
                rows.append(assess(state, early, prior, -a))
        # Repeated and Redraw share the exact same last goal transition.
        # Their physical states can differ because of the earlier change.
        for target in (a, b) if repeated else (a, -a, b):
            rows.append(assess(state, late, prior, target))
    return np.stack(rows)


def trial(case, i):
    return ROOT / "trials" / f"{case}-{i}.npz"


def metadata(case, i):
    return {
        "case": case,
        "fit": i,
        "source": archive.digest(path(case, i)),
        "parent": archive.digest(path("parent", i)),
        "bodies": archive.BODIES,
        "primary": streaming.MAIN,
        "delays": archive.DELAYS,
        "starts": seeds(i),
        "native_fields": archive.RESULTS,
        "families": FAMILIES,
        "world_seeds": [hidden_seeds(i, f)[0] for f in FAMILIES],
        "motor_seeds": [hidden_seeds(i, f)[1] for f in FAMILIES],
        "scenarios": SCENARIOS,
        "memory": MEMORY,
        "fields": FIELDS,
        "events": EVENTS,
        "window": WINDOW,
        "interval_ms": 40,
    }


def shapes():
    return {
        "native": (len(archive.BODIES), len(archive.DELAYS), cohort.LIVES, len(archive.RESULTS)),
        "hidden": (len(FAMILIES), len(archive.DELAYS), len(SCENARIOS), len(MEMORY), cohort.LIVES, len(FIELDS)),
    }


def check(case, i, data):
    meta = metadata(case, i)
    dims = shapes()
    if set(data) != meta.keys() | dims.keys() or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in meta.items()
    ):
        raise ValueError("Wrong volatility sources or experimental conditions")
    for k, shape in dims.items():
        row = data[k]
        if row.shape != shape or row.dtype != np.float64 or not np.isfinite(row).all():
            raise ValueError(f"Invalid volatility measurements for {k}")
    native, h = data["native"], data["hidden"]
    if (
        np.max(abs(native[..., :3])) > 1.00001
        or (native[..., 3:] < 0).any()
        or (native[..., 3] % 1).any()
        or (native[..., 4] > 1.00001).any()
        or np.max(abs(h)) > 1.00001
        or not np.allclose(h[..., -1], h[..., 3:5].mean(-1), rtol=0, atol=1e-12)
    ):
        raise ValueError("Invalid volatility rewards, failures, power or scoring windows")
    if (
        not np.array_equal(h[:, :, :, 0, :, :2], h[:, :, :, 1, :, :2])
        or not np.array_equal(h[:, 1, :, 0, :, 2], h[:, 1, :, 1, :, 2])
        or (h[:, :, 1:4, :, :, 0] != h[:, :, 1:2, :, :, 0]).any()
        or not np.array_equal(h[:, :, 4, :, :, 0], h[:, :, 5, :, :, 0])
    ):
        raise ValueError("Unmatched physical histories or impossible early effect of memory erasure")


def read(case, i):
    with np.load(trial(case, i), allow_pickle=False) as t:
        data = dict(t)
    check(case, i, data)
    return {k: data[k] for k in shapes()}


def _visit(job):
    case, i, kind, body, delay = job
    net = model(case, i)
    if kind == "hidden":
        return hidden(net, body, *hidden_seeds(i, body), delay)
    starts = seeds(i)
    full_rate = np.full((250, len(starts)), 2, np.uint8)
    native, calls = streaming.rollout(net, body, starts, delay, schedule=full_rate)
    if not np.array_equal(calls, full_rate):
        raise ValueError("All updates should receive a fresh packet")
    return native[:, : len(archive.RESULTS)]


def evaluate(cases, fits, jobs, *, resume, replay):
    """Keep only complete case/fit pairs and never overwrite a trial during replay."""
    with ProcessPoolExecutor(jobs) as pool:
        for i, case in product(fits, cases):
            model(case, i)
            target = trial(case, i)
            if replay or resume and target.exists():
                saved = read(case, i)
                if not replay:
                    continue
            elif target.exists():
                raise ValueError("Existing volatility visit. Use --resume or --replay.")
            data = metadata(case, i)
            for key, names in (("native", archive.BODIES), ("hidden", FAMILIES)):
                visits = pool.map(_visit, product([case], [i], [key], names, archive.DELAYS))
                data[key] = np.stack(list(visits)).reshape(shapes()[key])
            check(case, i, data)
            if replay:
                for k, row in saved.items():
                    np.testing.assert_allclose(
                        data[k], row, rtol=0, atol=1e-8, equal_nan=False, err_msg=f"{case} {i} {k}"
                    )
            else:
                archive.output(target, **data)
                read(case, i)
            print("Verified" if replay else "Recorded", "volatility", case, i, flush=True)


def validate():
    files = set()
    for case, i in product(CASES, FITS):
        model(case, i)
        read(case, i)
        files.update((path(case, i), trial(case, i)))
    if {p for p in files if ROOT in p.parents} != set(ROOT.rglob("*.npz")):
        raise ValueError("Check the volatility file inventory")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def scores(h):
    """Keep training blocks intact. A positive memory effect favors retaining the original state."""
    result = {}
    for j, name in enumerate(SCENARIOS):
        intact, erased = h[:, :, :, j, 0], h[:, :, :, j, 1]
        a = intact[..., -1]
        result[name] = {
            "first": float(intact[..., 3].mean()),
            "next": float(intact[..., 4].mean()),
            "mean": float(a.mean()),
            "erased_first": float(erased[..., 3].mean()),
            "erased_next": float(erased[..., 4].mean()),
            "erased": float(erased[..., -1].mean()),
            "memory": statistics.effect(a, erased[..., -1]),
            "memory_by_delay": dict(
                zip(map(str, archive.DELAYS), (a - erased[..., -1]).mean((0, 1, 3)).tolist(), strict=True)
            ),
            "by_delay": dict(zip(map(str, archive.DELAYS), a.mean((0, 1, 3)).tolist(), strict=True)),
            "by_family": dict(zip(FAMILIES, a.mean((0, 2, 3)).tolist(), strict=True)),
            "blocks": a.mean((1, 2, 3)).tolist(),
        }
    return result


def summary():
    records, conditions = {}, {}
    for case in CASES:
        for i in FITS:
            model(case, i)
        rows = [read(case, i) for i in FITS]
        records[case] = statistics.summary(np.stack([row["native"] for row in rows]))
        conditions[case] = scores(np.stack([row["hidden"] for row in rows]))
    changes = {
        key: statistics.effect(*(conditions[k][key]["blocks"] for k in ("hazard", "single"))) for key in SCENARIOS
    }
    return {
        "fits": list(FITS),
        "starts": [seeds(i) for i in FITS],
        "records": records,
        "scores": conditions,
        "native": statistics.effect(records["hazard"]["blocks"], records["single"]["blocks"]),
        "comparisons": changes,
        "tests": statistics.family({k: changes[k] for k in ("repeated", "stable")}),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--fits", nargs="+", type=int, choices=FITS, default=list(FITS))
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.jobs < 1 or any(len(set(xs)) != len(xs) for xs in (args.cases, args.fits)):
        p.error("Expected a positive job count and unique cases and training seeds")
    if args.train:
        for i, case in product(args.fits, args.cases):
            fit(case, i, resume=args.resume)
    else:
        evaluate(args.cases, args.fits, args.jobs, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
