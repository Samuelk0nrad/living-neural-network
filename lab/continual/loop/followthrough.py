"""Use the same weights with more time, new information and a physical disturbance."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from ..adaptation.results import resample
from . import archive, capacity, cohort, consequence, interrupt, statistics, streaming

ROOT = cohort.FOLDER / "followthrough"
METHODS = ("once", "private", "fresh")
ARMS = ("free", "replay", "quiet")
PERIODS = ("gap", "recovery")
WINDOWS, GAP, CABLES = 250, 8, 128


def design(series):
    if series == "capacity":
        return capacity.CASES, capacity.FITS
    return consequence.SERIES[series].cases, cohort.FITS


def starts(i):
    first = 690000 + cohort.LIVES * cohort.FITS.index(i)
    return tuple(range(first, first + cohort.LIVES))


def cable_seed(i):
    return 700000 + 1000 * cohort.FITS.index(i)


def checkpoint(series, case, i):
    cases, fits = design(series)
    if case not in cases or i not in fits:
        raise ValueError("Unregistered follow-through case or fit")
    if series == "capacity":
        return capacity.model(case, i, "online"), archive.digest(capacity.path(case, i, "online"))
    study = consequence.SERIES[series]
    return consequence.model(study, case, i), archive.digest(study.path(case, i))


def trial(series, case, i):
    return ROOT / series / f"{case}-{i}.npz"


def visit(job):
    net, seeds, name, delay = job
    rows = []
    for method in METHODS:
        schedule = np.full((WINDOWS, len(seeds)), 1 if method == "once" else 2, np.uint8)
        measurements, calls = streaming.rollout(
            net,
            name,
            seeds,
            delay,
            schedule=schedule,
            evidence="repeat" if method == "private" else "fresh",
            length=WINDOWS,
        )
        if not np.array_equal(calls, schedule):
            raise ValueError("Missed a scheduled recurrent call")
        rows.append(measurements)
    return np.stack(rows)


def cable(net, seed):
    """Keep the original endpoint scoring clock and separate response from recovery."""
    data = interrupt.probe(net, seed, count=CABLES, gap=GAP, online=True, full_rate=True)
    free, replay, quiet = data[[interrupt.ARMS.index(k) for k in ARMS]]
    if (
        not np.all(data[..., 3] == 2)
        or not np.array_equal(free[:, 0], replay[:, 0])
        or not np.array_equal(free[:, 0], quiet[:, 0])
        or not np.array_equal(replay[:, 1 : GAP + 1, 2], quiet[:, 1 : GAP + 1, 2])
    ):
        raise ValueError("Cable clocks, cue histories or replayed commands disagree")
    x = np.stack((free, replay, quiet))
    return np.stack((x[:, :, 1 : GAP + 1].mean(2), x[:, :, GAP + 1 :].mean(2)), 2)


def metadata(series, case, i, source):
    return {
        "series": series,
        "case": case,
        "fit": i,
        "source": source,
        "seeds": starts(i),
        "windows": WINDOWS,
        "bodies": streaming.MAIN,
        "delays": archive.DELAYS,
        "methods": METHODS,
        "fields": streaming.FIELDS,
        "cable_seed": cable_seed(i),
        "cable_count": CABLES,
        "arms": ARMS,
        "periods": PERIODS,
        "cable_fields": interrupt.FIELDS,
        "gap": GAP,
        "recovery": interrupt.RETURN,
    }


def check(data, expected):
    if set(data) != {*expected, "native", "cable"} or any(not np.array_equal(data[k], v) for k, v in expected.items()):
        raise ValueError("Different checkpoint or follow-through design")
    native, h = data["native"], data["cable"]
    if (
        native.shape != (len(METHODS), len(streaming.MAIN), len(archive.DELAYS), cohort.LIVES, len(streaming.FIELDS))
        or h.shape != (len(ARMS), CABLES, len(PERIODS), len(interrupt.FIELDS))
        or not np.isfinite(native).all()
        or not np.isfinite(h).all()
        or (abs(native[..., :3]) > 1.000001).any()
        or (native[..., 3] < 0).any()
        or (native[..., 3] % 1).any()
        or (native[..., 4:] < 0).any()
        or (native[..., 4] > 1.000001).any()
        or (native[..., 6] > 1.000001).any()
        or (native[..., 7] > 2.000001).any()
        or (native[0, ..., 7] != 0).any()
        or not (native[..., 5] == np.array([1, 2, 2])[:, None, None, None]).all()
        or (abs(h[..., 0]) > 1.000001).any()
        or (h[..., 1:3] < 0).any()
        or (h[..., 2] > 1.000001).any()
        or (h[..., 3] != 2).any()
        or not np.array_equal(h[1, :, 0, 2], h[2, :, 0, 2])
    ):
        raise ValueError("Invalid motor outcomes or cable replay")


def read(series, case, i):
    with np.load(trial(series, case, i), allow_pickle=False) as raw:
        data = dict(raw)
    check(data, metadata(series, case, i, checkpoint(series, case, i)[1]))
    return data["native"], data["cable"]


def evaluate(series, cases, fits, jobs, *, resume, replay):
    with ProcessPoolExecutor(jobs) as pool:
        for i, case in product(fits, cases):
            net, source = checkpoint(series, case, i)
            path = trial(series, case, i)
            if replay or resume and path.exists():
                recorded = read(series, case, i)
                if not replay:
                    continue
            elif path.exists():
                raise FileExistsError("Use --resume or --replay to keep existing measurements")
            data = metadata(series, case, i, source)
            pending = pool.submit(cable, net, cable_seed(i))
            tasks = product([net], [starts(i)], streaming.MAIN, archive.DELAYS)
            rows = np.stack(list(pool.map(visit, tasks)), 1)
            data["native"] = rows.reshape(len(METHODS), len(streaming.MAIN), len(archive.DELAYS), *rows.shape[2:])
            data["cable"] = pending.result()
            check(data, metadata(series, case, i, source))
            if replay:
                for k, prior in zip(("native", "cable"), recorded, strict=True):
                    np.testing.assert_allclose(data[k], prior, rtol=0, atol=1e-8, equal_nan=False, err_msg=str(path))
            else:
                archive.output(path, **data)
                read(series, case, i)
            print("Verified" if replay else "Recorded", "followthrough", series, case, i, flush=True)


def validate():
    files = {}
    shared = {}
    for series in ("capacity", *consequence.SERIES):
        for case, i in product(*design(series)):
            results = read(series, case, i)
            # Compare every reused checkpoint, including the two unscaled
            # continuations shared by the combined and scaled studies.
            if case == ("baseline" if series == "capacity" else "parent"):
                name = "parent"
            elif (
                series in ("combined", "scaled")
                and "scaled" in consequence.SERIES
                and case in consequence.SERIES["scaled"].short
            ):
                name = case
            else:
                name = None
            if name is not None:
                original = shared.setdefault((i, name), results)
                if any(not np.array_equal(a, b) for a, b in zip(original, results, strict=True)):
                    raise ValueError(f"Different shared {name} trajectories for {series} fit {i}")
            path = trial(series, case, i)
            files[str(path.relative_to(cohort.FOLDER))] = archive.digest(path)
    if set(files) != {str(p.relative_to(cohort.FOLDER)) for p in ROOT.rglob("*.npz")}:
        raise ValueError("Unexpected follow-through archives")
    return files


def summarize(rows, fits):
    native, h = (np.stack(group) for group in zip(*rows, strict=True))
    if len(native) != len(fits):
        raise ValueError("Missing paired training blocks")
    draws = resample(fits, 12009)

    def effect(a, b):
        delta = np.asarray(a) - np.asarray(b)
        lo, hi = np.quantile(delta[draws].mean(1), [0.025, 0.975])
        return {
            "gain": float(delta.mean()),
            "low": float(lo),
            "high": float(hi),
            "positive": int((delta > 0).sum()),
            "negative": int((delta < 0).sum()),
            "blocks": delta.tolist(),
        }

    out = {}
    for j, method in enumerate(METHODS):
        x = native[:, j]
        out[method] = {
            "mean": float(x[..., 0].mean()),
            "margins": x[..., 0].mean((0, 1, 3)).tolist(),
            "ordinary": statistics.counts(x, 0),
            "delayed_failures": statistics.counts(x, 1),
            "power": float(x[..., 4].mean()),
            "blocks": statistics.endpoint(x).tolist(),
        }
    out["extra"] = effect(out["private"]["blocks"], out["once"]["blocks"])
    out["information"] = effect(out["fresh"]["blocks"], out["private"]["blocks"])
    out["cable"] = {}
    for j, period in enumerate(PERIODS):
        free, replay, quiet = h[:, :, :, j, 0].mean(2).T
        out["cable"][period] = {
            "free": float(free.mean()),
            "replay": float(replay.mean()),
            "quiet": float(quiet.mean()),
            "power": float(h[:, 0, :, j, 2].mean()),
            "response": effect(free, replay),
            "disturbance": effect(free, quiet),
        }
    return out


def summary():
    out = {}
    for series in ("capacity", *consequence.SERIES):
        cases, fits = design(series)
        out[series] = {
            "fits": list(fits),
            "starts": [list(starts(i)) for i in fits],
            "records": {k: summarize([read(series, k, i) for i in fits], fits) for k in cases},
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    p.add_argument("--series", choices=("capacity", *consequence.SERIES), required=True)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--fits", nargs="+", type=int)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    all_cases, all_fits = design(args.series)
    cases, fits = args.cases or all_cases, args.fits or all_fits
    if args.jobs < 1 or any(
        len(set(xs)) != len(xs) or not set(xs).issubset(allowed)
        for xs, allowed in ((cases, all_cases), (fits, all_fits))
    ):
        p.error("Expected a positive job count and unique registered cases and fits")
    evaluate(args.series, cases, fits, args.jobs, resume=args.resume, replay=args.replay)
