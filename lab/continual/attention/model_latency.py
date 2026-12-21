"""Time all trained motion, history and scale settings on one pinned CPU."""

import argparse
import gzip
import json
import os
import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .. import file_trials
from . import horizon, latency, motion, scale, trust

INIT = 341
PREFILL, WARMUP, SAMPLES = 128, 50, 1000
STUDIES = {"motion": motion, "horizon": horizon, "scale": scale}
CASES = {"motion": motion.CASES, "horizon": horizon.CASES, "scale": scale.COMBINATIONS}
CACHE = trust.CACHE / "model-latency"
SOURCE = trust.FOLDER / "data/model-latency.json.gz"


def schedule():
    """Interleave sizes. Keep both scale rules together and vary which runs first."""
    rng = np.random.default_rng(7315)
    groups = [(key, case) for key, study in STUDIES.items() for case in study.CASES]
    for i in rng.permutation(len(groups)):
        study, case = groups[i]
        if study == "scale":
            for rule in rng.permutation(trust.REFERENCE):
                yield study, case + "/" + str(rule)
        else:
            yield study, case


def source(study, case):
    """Resolve the actual checkpoint, independently of its feedback rule."""
    key, rule = scale.COMBINATIONS[case] if study == "scale" else (case, "fixed8")
    path = motion.checkpoint(STUDIES[study].OUTPUT, key, INIT)
    return key, rule, path


def identity(study, case, record):
    key, rule, _ = source(study, case)
    if study == "scale":
        scale.verify_row(record, INIT, key)
        history, size = 8, scale.dimensions(key)[2]
    elif study == "motion":
        _, width, history, _, _ = motion.CASES[key]
        size = motion.COUNTS[width]
    else:
        width, history, _, _ = horizon.CASES[key]
        size = motion.COUNTS[width]
    if (record["case"], record["init"], record["updates"], record["parameters"]) != (key, INIT, motion.UPDATES, size):
        raise ValueError(f"Unexpected training record for {study} {case}")
    return {
        "study": study,
        "case": case,
        "init": INIT,
        "sha256": record["sha256"],
        "parameters": size,
        "history": history,
        "reward_window": 18 if rule == "adaptive" else 8,
    }


def load(study, case):
    key, rule, path = source(study, case)
    meta = identity(study, case, json.loads(path.with_suffix(".json").read_text()))
    if file_trials.fingerprint(path) != meta["sha256"]:
        raise ValueError(f"Checkpoint changed for {study} {case}")
    net = scale.load(path, key, rule) if study == "scale" else STUDIES[study].load(path, key)
    if (net.history, net.reward_window, net.penalty) != (meta["history"], meta["reward_window"], 0.001) or sum(
        w.size for w in net.weights
    ) != meta["parameters"]:
        raise ValueError("Unexpected inference configuration")
    for w in net.weights:
        w.flags.writeable = False
    return net, meta


def settings():
    return {
        "seed": latency.SEED,
        "ticks": latency.TICKS,
        "deadline_ns": latency.DEADLINE,
        "menu_block": latency.BLOCK,
        "phases": list(latency.PHASES),
        "samples": SAMPLES,
        "warmup": WARMUP,
        "prefill": PREFILL,
        "threads": dict.fromkeys(latency.THREADS, "1"),
    }


def machine():
    if any(os.getenv(k) != "1" for k in latency.THREADS):
        raise ValueError("Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 before startup")
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1:
        raise ValueError("Pin the timing process to one logical CPU")
    cpu_info = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next(s.split(":", 1)[1].strip() for s in cpu_info if s.startswith("model name"))
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return {
        "cpu": cpu,
        "affinity": affinity,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": {k: blas.get(k) for k in ("name", "version")},
    }


def write(path, data):
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
    tmp.replace(path)


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def collect(folder):
    """Keep the original samples even if another training run is still in progress."""
    data = {**machine(), **settings(), "runs": []}
    folder.mkdir(parents=True, exist_ok=True)
    jobs = list(schedule())
    for study, case in jobs:
        # Fail before collecting any times if a fit has not finished yet.
        load(study, case)
    data["start"] = datetime.now(UTC).isoformat()
    for i, (study, case) in enumerate(jobs, 1):
        net, row = load(study, case)
        row["start"] = datetime.now(UTC).isoformat()
        row["load1"] = os.getloadavg()[0]
        layouts = latency.measure(net, latency.SEED, samples=SAMPLES, warmup=WARMUP, prefill=PREFILL)
        stats = [r.pop("us")["controller"] for r in layouts.values()]
        row["layouts"] = layouts
        data["runs"].append(row)
        write(folder / f"timing-{i:02}.json.gz", row)
        print(
            f"{i}/{len(jobs)} {study} {case}, worst p99 {max(s['p99'] for s in stats) / 1000:.3f} ms, "
            f"max {max(s['max'] for s in stats) / 1000:.3f} ms, misses {sum(s['misses'] for s in stats)}",
            flush=True,
        )
    data["end"] = datetime.now(UTC).isoformat()
    write(folder / SOURCE.name, data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=CACHE)
    args = parser.parse_args()
    collect(args.folder)
