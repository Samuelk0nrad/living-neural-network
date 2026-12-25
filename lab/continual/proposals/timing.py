"""Cross actual CPU decision time with forecast budget on four physical layouts."""

import argparse
import os
from datetime import UTC, datetime

import numpy as np

from .. import proposal_sampling
from ..attention import latency, model_latency
from ..trust import timing as old
from . import budget, fit, spec

CASES = (*fit.CASES, "split", *budget.CASES)
SEED = 11017
LABELS = ("busy", "repeat")
OUTPUT = spec.DATA / "timing.json.gz"
FOLDER = spec.CACHE / "timing"
WARMUP = old.WARMUP


def schedule():
    rng = np.random.default_rng(SEED)
    for position in rng.permutation(len(spec.FITS)).tolist():
        init = spec.FITS[position]
        name = tuple(old.LAYOUTS)[position % len(old.LAYOUTS)]
        for i in rng.permutation(len(CASES)).tolist():
            yield init, name, latency.SEED + position, CASES[i]


def settings():
    return {
        "order": SEED,
        "threads": dict.fromkeys(latency.THREADS, "1"),
        "phases": list(latency.PHASES),
        "forecast_counts": {k: budget.calls(k) for k in CASES},
        "deadline_ns": latency.DEADLINE,
        "decisions": latency.BLOCK,
        "warmup": WARMUP,
    }


def collect(label):
    data = dict(
        **model_latency.machine(),
        **settings(),
        label=label,
        logical_cpus=os.cpu_count(),
        start=datetime.now(UTC).isoformat(),
        runs=[],
    )
    for init, name, seed, key in schedule():
        net, digest = budget.load(init, key)
        row = {"init": init, "name": name, "seed": seed, "case": key, "sha256": digest, "load1": os.getloadavg()[0]}
        row.update(old.measure(net, name, seed))
        data["runs"].append(row)
        if len(data["runs"]) % len(CASES) == 0:
            print(len(data["runs"]), init, name, round(row["load1"], 2), flush=True)
    data["end"] = datetime.now(UTC).isoformat()
    validate(data)
    FOLDER.mkdir(parents=True, exist_ok=True)
    model_latency.write(FOLDER / (label + ".json.gz"), data)
    return data


def validate(data):
    if data["label"] not in LABELS or any(data[k] != v for k, v in settings().items()):
        raise ValueError("Unexpected timing settings")
    if len(data["affinity"]) != 1 or not 0 <= data["affinity"][0] < data["logical_cpus"]:
        raise ValueError("Timing requires one CPU")
    duration = (datetime.fromisoformat(data["end"]) - datetime.fromisoformat(data["start"])).total_seconds()
    if duration <= 0 or sum(row["wall_ns"] for row in data["runs"]) > duration * 1e9:
        raise ValueError("Impossible timing duration")
    known = {}
    times = {}
    for expected, row in zip(schedule(), data["runs"], strict=True):
        init, name, seed, key = expected
        if (
            tuple(row[k] for k in ("init", "name", "seed", "case")) != expected
            or row["sha256"] != budget.load(init, key)[1]
        ):
            raise ValueError("Timing order or weights differ")
        if seed not in known:
            draws = proposal_sampling.menus(seed, old.LAYOUTS[name][1], old.MODE)
            known[seed] = old.fingerprint(draws)
        if row["menus"] != known[seed]:
            raise ValueError("Different base draw stream")
        raw = np.asarray(row["samples_ns"])
        if (
            raw.shape != (latency.BLOCK, len(latency.PHASES))
            or raw.dtype.kind != "i"
            or np.any(raw <= 0)
            or np.any(raw > np.iinfo(np.int64).max // raw.size)
            or raw.sum() > row["wall_ns"]
            or row["cpu_ns"] <= 0
            or not 0 <= row["load1"] < np.inf
        ):
            raise ValueError("Invalid phase timing")
        times[key, init] = raw
    return np.array([[times[k, i] for i in spec.FITS] for k in CASES])


def checked(items):
    if [block["label"] for block in items] != list(LABELS) or any(
        items[0][k] != items[1][k] for k in ("cpu", "affinity", "numpy", "blas", "python")
    ):
        raise ValueError("Expected two measurements on the same host")
    return np.stack([validate(block) for block in items])


def read():
    return checked(model_latency.read(OUTPUT))


def stats(ns):
    x = ns.ravel() / 1e6
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "p50": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "worst": float(x.max()),
        "misses": int(np.sum(ns > latency.DEADLINE)),
    }


def summary(samples):
    loop = samples.sum(-1)
    ctrl = loop - samples[..., latency.PHASES.index("physics")]
    return {
        "controller": stats(ctrl),
        "loop": stats(loop),
        "warm": stats(ctrl[..., WARMUP:]),
        "warm_loop": stats(loop[..., WARMUP:]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", choices=LABELS)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if args.collect:
        collect(args.collect)
    if args.publish:
        items = [model_latency.read(FOLDER / (label + ".json.gz")) for label in LABELS]
        checked(items)
        model_latency.write(OUTPUT, items)
    if args.publish or not args.collect:
        for i, item in enumerate(read()):
            for name, raw in zip(CASES, item, strict=True):
                print(LABELS[i], name, summary(raw)["controller"])
