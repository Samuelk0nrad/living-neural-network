"""Vary only the physics budget before matched goal and online practice."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import pairwise, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import archive, capacity, cohort, development, policy, post, pretraining, statistics, streaming

ROOT = cohort.FOLDER / "pretrain-scale"
FITS = tuple(range(1240, 1248))
CASES = ("short", "long")
STAGES = ("physics", "goals", "online")
PHYSICS = (2048, 8192)
REPORT = 512
FIRST = 2210000
WINDOWS = 250
PRICE = 0.25
# The original first goal report is in the training cache, outside the portable archive.
REFERENCE = "9fc8ac2085deb38c82b3a67daf5c8edee3ebe1d22de30b3ced7e57079bbfa937"


def starts(i):
    if not isinstance(i, (int, np.integer)) or i not in FITS:
        raise ValueError("Unregistered physics budget fit")
    first = FIRST + 8 * FITS.index(i)
    return list(range(first, first + 8))


def schedule(i, stage):
    """Local update counts. The archived short run originally combined physics and goals."""
    starts(i)
    base = cohort.recipe("base", i)
    online = post.schedule(i)
    if (
        stage not in STAGES[1:]
        or (base.width, base.pretrain, base.updates, base.stream, base.lr) != (128, 0, 6144, i, 0.0014)
        or (online.width, online.pretrain, online.updates, online.stream, online.lr) != (128, 0, 3072, i + 200, 0.0007)
        or pretraining.schedule(i) != replace(base, pretrain=PHYSICS[0])
        or capacity.schedule("longer", i, "physics") != replace(base, pretrain=PHYSICS[1], updates=24576)
    ):
        raise ValueError("Changed physics budget or subsequent training recipe")
    return base if stage == "goals" else online


def path(case, i, stage):
    starts(i)
    if case not in CASES or stage not in STAGES:
        raise ValueError("Unregistered physics budget condition")
    if case == "short":
        return capacity.path("baseline", i, stage)
    if stage == "physics":
        return capacity.path("longer", i, stage)
    return ROOT / "models" / f"long-{i}-{stage}.npz"


def folder(i, stage):
    schedule(i, stage)
    return cohort.TRAIN / f"pretrain-scale-long-{i}-{stage}"


def _archived(case, i, stage):
    """Read only identity fields from the earlier study, never its outcomes."""
    origin = "baseline" if case == "short" else "longer"
    with np.load(capacity.trial(origin, i), allow_pickle=False) as old:
        if (
            old["case"] != origin
            or old["fit"] != i
            or not np.array_equal(old["stages"], STAGES)
            or old["sources"][STAGES.index(stage)] != archive.digest(path(case, i, stage))
        ):
            raise ValueError("Changed archived physics budget source")
    # This also checks the combined short goal history against its physics prefix.
    return capacity.model(origin, i, stage)


def _continuation(file, cfg, initial, parent_step, step):
    net, info = policy.load(file)
    source = {"sha256": archive.digest(initial), "seed": cfg.seed, "step": parent_step}
    rows = np.asarray(info["history"])
    if (
        info["recipe"] != asdict(cfg)
        or info.get("source") != source
        or info["step"] != step
        or net.count != 101640
        or rows.shape != (step // REPORT, 7)
        or not np.isfinite(rows).all()
        or not np.array_equal(rows[:, 0], np.arange(REPORT, step + 1, REPORT))
    ):
        raise ValueError("Wrong physics continuation parent, settings or updates")
    return net, rows


def model(case, i, stage, *, file=None):
    dest = path(case, i, stage)
    if stage != "physics":
        previous = STAGES[STAGES.index(stage) - 1]
        model(case, i, previous)
    if case == "short" or stage == "physics":
        if file is not None:
            raise ValueError("Reuse the original archived checkpoints")
        return _archived(case, i, stage)
    cfg = schedule(i, stage)
    parent_step = PHYSICS[1] if stage == "goals" else schedule(i, "goals").updates
    return _continuation(file or dest, cfg, path(case, i, previous), parent_step, cfg.updates)[0]


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _reference():
    i = FITS[0]
    original = pretraining.files(i, PHYSICS[0] + REPORT, cache=True)
    if archive.digest(original) != REFERENCE:
        raise ValueError("The archived 512-update reference changed")
    net, info = policy.load(original)
    _, goals = policy.load(path("short", i, "goals"))
    if (
        info["recipe"] != asdict(pretraining.schedule(i))
        or info.get("source") is not None
        or info["step"] != PHYSICS[0] + REPORT
        or info["history"] != goals["history"][: PHYSICS[0] // REPORT + 1]
    ):
        raise ValueError("Reference is not the first goal report from the short run")
    return net, info["history"][-1][1:]


def _train(cfg, work, initial, *, stop=None):
    from . import train

    train.fit(cfg, work, initial=initial, device="cuda", graph=True, report=REPORT, resume=True, stop=stop)
    train.release_graphs()


def verify():
    """Recreate 512 goal updates without shortening the cosine or touching any existing fit."""
    for i in FITS:
        model("short", i, "online")
        model("long", i, "physics")
    i = FITS[0]
    expected, metrics = _reference()
    initial, cfg = path("short", i, "physics"), schedule(i, "goals")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        _train(cfg, work, initial, stop=REPORT)
        net, rows = _continuation(work / f"step-{REPORT}.npz", cfg, initial, PHYSICS[0], REPORT)
        names = ("mix.weight", "mix.bias", "read.weight", "read.bias", "metrics")
        for name, old, new in zip(names, (*expected.arrays, metrics), (*net.arrays, rows[-1, 1:]), strict=True):
            if not _same(old, new):
                error = np.max(np.abs(old - new))
                raise ValueError(f"Short-parent CUDA replay differs at step 2560 in {name}, max error {error}")
    print("Verified all parents and exact first 512 goal updates for", i, flush=True)


def fit(i, *, resume):
    """Only the long physics parent needs new goal and online training."""
    model("short", i, "online")
    model("long", i, "physics")
    for previous, stage in pairwise(STAGES):
        cfg = schedule(i, stage)
        dest, work = path("long", i, stage), folder(i, stage)
        if not resume and (dest.exists() or work.exists()):
            raise FileExistsError(f"Existing {stage} fit for {i}. Use --resume to validate and reuse it.")
        if not dest.exists():
            final = work / f"step-{cfg.updates}.npz"
            if not final.exists():
                _train(cfg, work, path("long", i, previous))
            model("long", i, stage, file=final)
            development.copy_once(final, dest)
        model("long", i, stage)
        print("Verified physics budget", i, stage, flush=True)


def trial(i):
    starts(i)
    return ROOT / "trials" / f"{i}.npz"


def metadata(i):
    if (
        cohort.LIVES != 8
        or archive.DELAYS != (0, 40)
        or streaming.MAIN != ("polar", "arm", "raw_drone", "cartpole", "tracker", "quad", "rover")
        or archive.BODIES != (*streaming.MAIN, "tray", "crane", "tanks", "wheel")
        or statistics.FAILURES != ("raw_drone", "cartpole", "quad")
    ):
        raise ValueError("Changed native physics budget panel")
    return {
        "fit": i,
        "cases": CASES,
        "stages": STAGES,
        "sources": [[archive.digest(path(k, i, s)) for s in STAGES] for k in CASES],
        "physics": PHYSICS,
        "goals": schedule(i, "goals").updates,
        "online": schedule(i, "online").updates,
        "starts": starts(i),
        "bodies": archive.BODIES,
        "main": streaming.MAIN,
        "failures": statistics.FAILURES,
        "delays": archive.DELAYS,
        "fields": streaming.FIELDS,
        "windows": WINDOWS,
        "calls_per_window": 2,
        "price": PRICE,
    }


def check_values(x):
    if (
        x.shape != (len(CASES), len(archive.BODIES), len(archive.DELAYS), cohort.LIVES, len(streaming.FIELDS))
        or x.dtype != np.float64
        or not np.isfinite(x).all()
        or (abs(x[..., :3]) > 1.00001).any()
        or (x[..., 3:] < 0).any()
        or (x[..., 3] % 1).any()
        or (x[..., 3] > 2 * WINDOWS).any()
        or any(x[:, j, ..., 3].any() for j, b in enumerate(archive.BODIES) if b not in statistics.FAILURES)
        or (x[..., 4] > 1.00001).any()
        or (x[..., 5] != 2).any()
        or (x[..., 6] > 1).any()
        or (x[..., 7] > 2.00001).any()
    ):
        raise ValueError("Invalid native scores, failures or full-rate calls")


def read(i):
    for case in CASES:
        model(case, i, "online")
    meta = metadata(i)
    with np.load(trial(i), allow_pickle=False) as raw:
        if (
            len(raw.files) != len(meta) + 1
            or set(raw) != {*meta, "values"}
            or any(not _same(raw[k], v) for k, v in meta.items())
        ):
            raise ValueError("Changed physics budget sources, starts or measurement settings")
        values = raw["values"]
    check_values(values)
    return values


def _visit(net, body, seeds, delay):
    plan = np.full((WINDOWS, len(seeds)), 2, np.uint8)
    row, calls = streaming.rollout(net, body, seeds, delay, schedule=plan, length=WINDOWS, price=PRICE)
    if calls.shape != plan.shape or (calls != 2).any():
        raise ValueError("Expected both fresh readings in every 80 ms interval")
    return row


def measure(pool, i):
    nets = {k: model(k, i, "online") for k in CASES}
    seeds = starts(i)
    tasks = {
        (k, b, d): pool.submit(_visit, net, b, seeds, d)
        for b in sorted(archive.BODIES, key=lambda body: body != "quad")
        for k, net in nets.items()
        for d in archive.DELAYS
    }
    rows = np.stack([tasks[key].result() for key in product(CASES, archive.BODIES, archive.DELAYS)])
    return rows.reshape(len(CASES), len(archive.BODIES), len(archive.DELAYS), *rows.shape[1:])


def collect(pool, i, *, resume, replay):
    dest = trial(i)
    if resume and replay:
        raise ValueError("Replay must recompute every visit")
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(i)
        return
    previous = read(i) if replay else None
    meta = metadata(i)
    values = measure(pool, i)
    check_values(values)
    if not replay:
        archive.output(dest, **meta, values=values)
        previous = read(i)
    if not _same(values, previous):
        raise ValueError(f"Different physics budget measurements for fit {i}")
    print("Replayed" if replay else "Measured", "physics budget", i, flush=True)


def validate():
    files = {path("long", i, stage) for i in FITS for stage in STAGES[1:]} | {trial(i) for i in FITS}
    if set(ROOT.rglob("*.npz")) != files:
        raise ValueError("Incomplete or unexpected physics budget archive")
    for i in FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("verify", "train", "evaluate", "replay"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    fits = args.fits or FITS
    if args.jobs < 1 or len(set(fits)) != len(fits) or args.resume and (args.verify or args.replay):
        parser.error("Use positive jobs, distinct fits and --resume only with --train or --evaluate")
    if args.verify:
        if args.fits and args.fits != [FITS[0]]:
            parser.error("The 512-update CUDA check uses only fit 1240")
        verify()
    elif args.train:
        for i in fits:
            fit(i, resume=args.resume)
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            for i in fits:
                collect(pool, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
