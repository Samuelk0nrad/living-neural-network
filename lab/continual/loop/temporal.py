"""Learn how long a shared action forecast should look ahead. Evaluate only real steering."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import (
    archive,
    cohort,
    effects,
    interference,
    policy,
    post,
    statistics,
    streaming,
    teaching,
)

ROOT = cohort.FOLDER / "temporal"
ARMS = ("learned", "short", "long", "uniform", "mean", "shuffled", "motor")
METHODS = ("parent", *ARMS)
EVENTS = 32
STEPS = 512
SCHEDULES = ("mean", "shuffled")


def recipe(arm, i):
    if arm not in ARMS or i not in cohort.FITS:
        raise ValueError("Unregistered temporal schedule")
    start = 1030000 + STEPS * cohort.FITS.index(i)
    clock = "motor_only" if arm == "motor" else "amplify"
    return replace(effects.schedule(clock, i, start), updates=STEPS, batch=teaching.BATCH)


def starts(i):
    first = 1040000 + cohort.LIVES * cohort.FITS.index(i)
    return tuple(range(first, first + cohort.LIVES))


def path(arm, i):
    if arm not in METHODS or i not in cohort.FITS:
        raise ValueError("Unregistered temporal file")
    return post.path("physics", i) if arm == "parent" else ROOT / "models" / f"{arm}-{i}.npz"


def trial(i):
    if i not in cohort.FITS:
        raise ValueError("Unknown temporal fit")
    return ROOT / "trials" / f"{i}.npz"


def fixed(arm, cfg, applied=None):
    """Controls with a uniform first step for any schedule derived from Learned."""
    data = np.full((cfg.updates, EVENTS), 1 / EVENTS, np.float32)
    if arm in ("short", "long"):
        data.fill(0)
        data[:, 3 if arm == "short" else -1] = 1
    elif arm in SCHEDULES:
        if np.shape(applied) != data.shape:
            raise ValueError("Expected complete duration weights from Learned")
        data[:] = applied
        if arm == "mean":
            data[1:] = data[1:].mean(0, dtype=np.float64)
        else:
            rng = np.random.default_rng(1039000 + cohort.FITS.index(cfg.seed))
            slots = len(cfg.shapes())
            for k in range(1, slots + 1):
                order = np.arange(k, cfg.updates, slots)
                data[order] = data[rng.permutation(order)]
    elif arm not in ("uniform", "motor"):
        raise ValueError("Expected a fixed control")
    return data


def control(arm, i, cfg):
    if arm == "learned":
        return None
    applied = model("learned", i)[1]["applied"] if arm in SCHEDULES else None
    return fixed(arm, cfg, applied)


def source(arm, i):
    return {
        "parent": archive.digest(path("parent", i)),
        "arm": arm,
        "columns": list(teaching.COLUMNS),
        "durations": list(range(1, EVENTS + 1)),
        "packet_ms": 40,
        "outer_lr": teaching.META_LR,
        "clip": teaching.CLIP,
        "gap_factor": teaching.AMPLIFY,
        "schedule": archive.digest(path("learned", i)) if arm in SCHEDULES else None,
    }


def model(arm, i):
    if arm == "parent":
        return post.check(path(arm, i), "physics", i), None
    cfg = recipe(arm, i)
    net, info = policy.load(path(arm, i))
    weights = np.asarray(info["applied"])
    packets = np.asarray(info["packets"])
    if (
        info["recipe"] != asdict(cfg)
        or info["source"] != source(arm, i)
        or info["step"] != cfg.updates
        or net.count != 101640
        or set(info) != {"recipe", "source", "step", "applied", "packets", "derivatives", "history"}
        or weights.shape != (cfg.updates, EVENTS)
        or packets.shape != (cfg.updates,)
        or packets.dtype.kind not in "iu"
        or np.any((packets < 0) | (packets > cfg.steps - EVENTS))
        or np.shape(info["history"]) != (cfg.updates, len(teaching.COLUMNS))
        or np.shape(info["derivatives"]) != ((cfg.updates - 1, EVENTS) if arm == "learned" else (0,))
        or not all(np.isfinite(info[k]).all() for k in ("applied", "derivatives", "history"))
        or np.any(weights < 0)
        or not np.allclose(weights.sum(1), 1, rtol=0, atol=5e-7)
    ):
        raise ValueError("Temporal training record does not match the registered design")
    if arm == "learned":
        np.testing.assert_array_equal(weights[0], np.full(EVENTS, 1 / EVENTS))
    else:
        np.testing.assert_array_equal(weights, control(arm, i, cfg))
    return net, info


def fit(task):
    """Run on a single CPU thread. Repeated training must reproduce every byte of the file."""
    import torch

    from .temporal_learning import optimize

    arm, i, resume, replay = task
    torch.set_num_threads(1)
    cfg = recipe(arm, i)
    target = path(arm, i)
    model("parent", i)
    if replay or target.exists():
        model(arm, i)
        if not replay:
            if resume:
                return
            raise FileExistsError(target)
    net = interference.network(path("parent", i))
    info = optimize(net, cfg, control(arm, i, cfg))
    info.update(source=source(arm, i), recipe=asdict(cfg), step=cfg.updates)
    data = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    data["meta"] = json.dumps(info, allow_nan=False, sort_keys=True)
    if replay:
        with TemporaryDirectory() as folder:
            repeat = Path(folder) / target.name
            archive.output(repeat, **data)
            if archive.digest(repeat) != archive.digest(target):
                raise ValueError(f"Training replay changed {arm} {i}")
    else:
        archive.output(target, **data)
        model(arm, i)
    print("Retrained" if replay else "Trained", "temporal", arm, i, flush=True)


def identity(i):
    return {
        "fit": i,
        "methods": METHODS,
        "sources": tuple(archive.digest(path(k, i)) for k in METHODS),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "starts": starts(i),
        "fields": streaming.FIELDS,
        "cycles": 250,
    }


def check(rows, expected):
    values = rows["values"]
    shape = len(METHODS), len(archive.BODIES), len(archive.DELAYS), cohort.LIVES, len(streaming.FIELDS)
    if (
        set(rows) != set(expected) | {"values"}
        or any(not np.array_equal(rows[k], v) for k, v in expected.items())
        or values.shape != shape
        or not np.isfinite(values).all()
        or np.any(abs(values[..., :3]) > 1.00001)
        or np.any(values[..., 3] < 0)
        or np.any(values[..., 3] % 1)
        or np.any(values[..., streaming.FIELDS.index("calls")] != 2)
    ):
        raise ValueError("Inconsistent temporal measurements")


def read(i):
    with np.load(trial(i), allow_pickle=False) as data:
        rows = dict(data)
    check(rows, identity(i))
    return rows["values"]


def visit(job):
    file, seeds, body, delay = job
    net = policy.load(file)[0]
    schedule = np.full((250, len(seeds)), 2, np.uint8)
    values, actual = streaming.rollout(net, body, seeds, delay, schedule=schedule)
    np.testing.assert_array_equal(actual, schedule)
    return values


def check_files(i):
    model("parent", i)
    supplied = [model(k, i)[1]["packets"] for k in ARMS]
    if any(v != supplied[0] for v in supplied[1:]):
        raise ValueError("Unequal packet sampling")


def collect(pool, i, *, resume, replay):
    target = trial(i)
    check_files(i)
    if replay or target.exists():
        recorded = read(i)
        if not replay:
            if resume:
                return
            raise FileExistsError(target)
    jobs = product([path(k, i) for k in METHODS], [starts(i)], archive.BODIES, archive.DELAYS)
    visits = np.stack(list(pool.map(visit, jobs)))
    values = visits.reshape(len(METHODS), len(archive.BODIES), len(archive.DELAYS), *visits.shape[1:])
    meta = identity(i)
    check({**meta, "values": values}, meta)
    if replay:
        np.testing.assert_array_equal(values, recorded)
    else:
        archive.output(target, **meta, values=values)
        read(i)
    print("Replayed" if replay else "Measured", "temporal", i, flush=True)


def validate():
    files = set()
    for i in cohort.FITS:
        check_files(i)
        read(i)
        files.update(path(k, i) for k in ARMS)
        files.add(trial(i))
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Unexpected temporal measurements")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def profile(probabilities):
    """Convert probabilities on prefix lengths to coefficients on individual rewards."""
    p = np.asarray(probabilities, float)
    if p.shape != (EVENTS,) or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 5e-7:
        raise ValueError("Invalid duration distribution")
    times = np.arange(1, EVENTS + 1)
    impulse = np.cumsum((p / times)[::-1])[::-1]
    return {
        "probabilities": p.tolist(),
        "impulse": impulse.tolist(),
        "duration_ms": float(p @ times * 40),
        "reward_ms": float(impulse @ times * 40),
        "early": float(impulse[:4].sum()),
        "late": float(impulse[16:].sum()),
    }


def summarize(trials, schedules):
    n = len(cohort.FITS)
    values = np.asarray(trials)
    expected = (n, len(METHODS), len(archive.BODIES), len(archive.DELAYS), cohort.LIVES, len(streaming.FIELDS))
    if values.shape != expected or not np.isfinite(values).all():
        raise ValueError("Expected complete temporal trials")
    rows = dict(zip(METHODS, values.swapaxes(0, 1), strict=True))
    comparisons = {k: ("learned", k) for k in METHODS if k != "learned"}
    tests = statistics.compare(rows, comparisons)
    transfer = {
        k: statistics.effect(rows["learned"][:, statistics.EXTRA, ..., 0], rows[k][:, statistics.EXTRA, ..., 0])
        for k in comparisons
    }
    weights = np.array([info["applied"] for info in schedules], float)
    derivatives = np.array([info["derivatives"] for info in schedules], float)
    if weights.shape != (n, STEPS, EVENTS) or derivatives.shape != (n, STEPS - 1, EVENTS):
        raise ValueError("Expected one learned duration curve per block")
    mean = weights.mean(0)
    terms = {
        "uniform": profile(np.full(EVENTS, 1 / EVENTS)),
        "first": profile(mean[:64].mean(0)),
        "last": profile(mean[-64:].mean(0)),
        "overall": profile(mean.mean(0)),
    }
    return {
        "records": {k: statistics.summary(r) for k, r in rows.items()},
        "tests": tests,
        "transfer": transfer,
        "terms": terms,
        "fits": [profile(p) for p in weights.mean(1)],
        "mean_abs_derivative": float(np.abs(derivatives).mean()),
        "packet_counts": np.bincount(np.concatenate([s["packets"] for s in schedules]), minlength=33).tolist(),
    }


def summary():
    return summarize([read(i) for i in cohort.FITS], [model("learned", i)[1] for i in cohort.FITS])


def results(study):
    from .tables import estimate, number, table

    terms = study["terms"]
    stages = {"uniform": "Uniform", "first": "First 64", "last": "Last 64", "overall": "Overall"}
    tests = study["tests"]
    passed = [k.capitalize() for k, v in tests.items() if v["passed"]]
    duration = [p["duration_ms"] for p in study["fits"]]
    parts = [
        "# Can later steering teach the network how far to predict?",
        "[Study design](temporal-design.md) · [Initial horizon test](time-credit.md) · [Loss weights](teaching.md) · [Overview](README.md)",
        "A single forecast learns a weighted average over 32 possible durations. The next batch's control result changes the duration weights used in training. Each of twelve parents starts seven runs of 512 updates. The optimizer learns from 511 changes in steering. All controllers still send one command every 40 ms with the same network size and inputs.",
        "## Steering on fresh starts",
        "Short predicts the mean reward over 160 ms. Long uses 1.28 s. Uniform gives all 32 durations equal probability. Mean and Shuffled reuse the Learned schedules. Motor practices steering alone. Parent has no further training.",
        table(
            "Method|Seven main bodies|No lag|40 ms lag|Four additional bodies",
            (
                (k.capitalize(), number(row["mean"]), *(number(m) for m in row["margins"]), number(row["transfer"]))
                for k, row in study["records"].items()
            ),
        ),
        "### Learned minus each comparison",
        "The seven comparisons on the main bodies form one Holm family. Intervals use 20,000 paired resamples of twelve training blocks. Results on the additional bodies are descriptive.",
        table(
            "Comparison|Main difference [95% interval]|Improved runs|Adjusted p|Passed|Additional difference [95% interval]",
            (
                (
                    k.capitalize(),
                    estimate(row),
                    f"{row['positive']}/12",
                    number(row["adjusted"], 5),
                    "Yes" if row["passed"] else "No",
                    estimate(study["transfer"][k]),
                )
                for k, row in tests.items()
            ),
        ),
        (
            "Learned cleared the paired criteria against " + ", ".join(passed) + "."
            if passed
            else "No comparison cleared all the paired criteria."
        )
        + " The Mean comparison asks whether changing the distribution while training helped beyond its average. Shuffled asks whether its order mattered within each layout slot.",
        "## What the forecast learned to emphasize",
        "Each duration averages all rewards from the start through its final event. A uniform choice of duration already gives early rewards more weight. The first time column averages the duration. The second weights each reward's time by its actual coefficient. The last two columns show shares of that weight.",
        table(
            "Training|Mean duration (ms)|Mean reward time (ms)|First 160 ms|After 640 ms",
            (
                (
                    label,
                    number(terms[k]["duration_ms"], 1),
                    number(terms[k]["reward_ms"], 1),
                    number(terms[k]["early"]),
                    number(terms[k]["late"]),
                )
                for k, label in stages.items()
            ),
        ),
        (
            f"Mean durations over entire runs ranged from {min(duration):.1f} to {max(duration):.1f} ms. "
            f"The mean absolute derivative of the next batch's loss with respect to a duration logit was {study['mean_abs_derivative']:.8f}."
        ),
        table(
            "Time (ms)|First 64 probability|Last 64 probability|Overall probability|Overall reward weight",
            (
                (
                    str(40 * (j + 1)),
                    *(number(terms[k]["probabilities"][j], 6) for k in ("first", "last", "overall")),
                    number(terms["overall"]["impulse"][j], 6),
                )
                for j in range(EVENTS)
            ),
        ),
        "These weights describe which training targets received emphasis. They do not measure how far the controller reasons about any particular decision. The model never reads a duration or chooses among simulated futures during these visits.",
    ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("train", "retrain", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.arms and len(args.arms) != len(set(args.arms))):
        parser.error("Use positive process counts and non-repeated training files")
    if args.resume and (args.replay or args.retrain):
        parser.error("Use --resume only when training or evaluating")
    if args.arms and not (args.train or args.retrain):
        parser.error("Evaluate all methods on the same starts")
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.train or args.retrain:
            for arm in ARMS:
                if not args.arms or arm in args.arms:
                    list(pool.map(fit, [(arm, i, args.resume, args.retrain) for i in args.fits]))
        else:
            for i in args.fits:
                collect(pool, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
