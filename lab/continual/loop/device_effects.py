"""Remeasure the same 96 starts with both versions of Lag and Focus."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from . import archive, cohort, coverage, duration, statistics
from . import coverage_eval as trials

CASES = tuple(coverage.CONTROLS.values())
ROOT = coverage.MATCHED / "trials"


def path(i):
    if i not in coverage.FITS:
        raise ValueError("Unregistered training block")
    return ROOT / f"{i}.npz"


def metadata(i):
    return {
        "fit": i,
        "cases": CASES,
        "starts": trials.starts(i),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "fields": archive.RESULTS,
        "cpu_trial": archive.digest(trials.path(i)),
        "original": tuple(archive.digest(coverage.path(k, i)) for k in CASES),
        "retrained": tuple(archive.digest(coverage.path(k, i)) for k in coverage.CONTROLS),
    }


def check(meta, data):
    if set(data) != {*meta, "values"} or any(not np.array_equal(data[k], v) for k, v in meta.items()):
        raise ValueError("Different training files, starts or hardware comparison")
    shape = (len(CASES), *trials.shapes()["values"][1:])
    x = data["values"]
    if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("Unexpected device comparison")
    counts = x[..., 3]
    if (
        (np.abs(x[..., :3]) > 1.00001).any()
        or (counts < 0).any()
        or (counts % 1).any()
        or (counts > 500).any()
        or ((x[..., 4] < 0).any() or (x[..., 4] > 1.00001).any())
        or any(counts[:, j].any() for j, k in enumerate(archive.BODIES) if k not in statistics.FAILURES)
    ):
        raise ValueError("Impossible score, event or power")


def read(i):
    with np.load(path(i), allow_pickle=False) as raw:
        data = dict(raw)
    check(metadata(i), data)
    return data["values"]


def _visit(args):
    k, i, body, delay = args
    # Use the original starts and the corresponding retrained checkpoint.
    return duration.measure((k, i, body, delay, trials.PLAN), load=coverage.model)


def collect(pool, i, *, replay):
    old = read(i) if replay else None
    if not replay and path(i).exists():
        raise FileExistsError(path(i))
    trials.read(i)
    for name in coverage.CONTROLS:
        coverage.model(name, i)
    jobs = product(coverage.CONTROLS, [i], archive.BODIES, archive.DELAYS)
    rows = np.stack(list(pool.map(_visit, jobs))).reshape(len(CASES), *trials.shapes()["values"][1:])
    meta = metadata(i)
    data = {**meta, "values": rows}
    check(meta, data)
    if replay:
        np.testing.assert_array_equal(rows, old)
    else:
        archive.output(path(i), **data)
    print("Replayed" if replay else "Measured", "device comparison", i, flush=True)


def validate():
    inventory = {path(i) for i in coverage.FITS}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Incomplete device comparison")
    for i in coverage.FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(original, repeated):
    shape = (len(coverage.FITS), len(CASES), *trials.shapes()["values"][1:])
    if original.shape != shape or repeated.shape != shape:
        raise ValueError("Unexpected pairing")
    delta = (repeated - original)[..., 0].mean(-1)
    air = archive.BODIES.index("raw_drone")
    rover = archive.BODIES.index("rover")
    rows = {}
    for j, case in enumerate(CASES):
        d = delta[:, j]
        previous = np.delete(d, air, axis=1)
        vals = {
            "flight_0": d[:, air, 0],
            "flight_40": d[:, air, 1],
            "other": previous.mean((1, 2)),
            "rover": d[:, rover].mean(1),
        }
        rows[case] = {
            key: {"mean": float(x.mean()), "mean_absolute": float(np.abs(x).mean()), "blocks": x.tolist()}
            for key, x in vals.items()
        }
    return rows


def summary():
    cpu = np.stack([trials.read(i)["values"][[trials.CASES.index(k) for k in CASES]] for i in coverage.FITS])
    gpu = np.stack([read(i) for i in coverage.FITS])
    return summarize(cpu, gpu)


def results(rows):
    from .tables import number, table

    parts = [
        "# How much does retraining on different hardware change the score?",
        "[Hardware change](device-design.md) · [Original study](coverage-design.md)",
        "Both versions start from the same parent and exogenous draws. Every row gives GPU minus CPU reward on the same initial conditions with unchanged deployment code. The comparison combines matrix precision, optimizer implementation and other numerical details. It cannot identify any single cause. It also cannot estimate how widely scores vary across all retrainings.",
        "The first two columns for each recipe average eight planar starts per delay. The other ten bodies and rover average both delays. The rover contributes to the ten-body mean. Mean absolute change takes the absolute value after averaging each block, so opposite effects within a block can cancel.",
    ]
    for k in CASES:
        row = rows[k]
        by_run = [(i, *(number(r["blocks"][j], 5) for r in row.values())) for j, i in enumerate(coverage.FITS)]
        parts.extend(
            [
                "## " + k.title(),
                table(
                    "Run|Flight 0 ms|Flight 40 ms|Other ten|Rover",
                    [
                        *by_run,
                        ("Mean", *(number(r["mean"], 5) for r in row.values())),
                        ("Mean absolute", *(number(r["mean_absolute"], 5) for r in row.values())),
                    ],
                ),
            ]
        )
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=coverage.FITS, default=coverage.FITS)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)):
        parser.error("Choose positive workers and unique runs")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, replay=args.replay)


if __name__ == "__main__":
    main()
