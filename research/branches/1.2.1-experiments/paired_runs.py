"""Check matched exploration and re-score the first ten minutes of full camera lives.

This reads the two builder checkpoints made by the README commands. The camera
lives have one phase, no scheduled changes and no horizon passed to a brain.
Their first half is therefore also a ten-minute run. Use the same ten-minute
bench references and scoring functions as the shorter control lives.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from lab.bench import CACHE, _source_stamp, reference
from lab.brains import load
from lab.checkpoint import source_key
from lab.life import Record, Segment
from lab.suite import LIVES, Performance, measure
from lab.worlds import DT

SEEDS = (0, 1, 2)


def cache(spec, label, stamp):
    load(spec)(0)  # load the same brain dependencies the bench fingerprints
    return CACHE / "runs" / source_key(spec, label, stamp)


def read(folder, life, seed):
    key = hashlib.sha256(repr(life).encode()).hexdigest()[:16]
    path = folder / f"{life.name}-{seed}-{key}.npz"
    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["metadata"]))
        v, tags = data["valence"], data["tags"]
    if info["faults"] or info["error"] or len(v) != round(life.phases[0].minutes * 60 / DT):
        raise ValueError(f"faulty or incomplete run in {path}")
    return v, tags, int(info["stats"]["eye_opened"])


def compare(name, builder, control, stamp):
    full, short = [LIVES[name].scaled(factor) for factor in (1.0, 0.5)]
    if len(full.phases) != 1 or full.phases[0].events:
        raise ValueError("the prefix comparison requires one uninterrupted phase")
    n = round(short.phases[0].minutes * 60 / DT)
    records, shared, refs = [], [], []
    for seed in SEEDS:
        v, tags, opened = read(builder, full, seed)
        other, _, random_opened = read(control, full, seed)
        # On the selection tick the earliest eye can already turn off motion.
        first = min(t or len(v) + 1 for t in (opened, random_opened))
        np.testing.assert_array_equal(v[:first - 1], other[:first - 1])
        shared.append(first - 1)
        records.append(Record(v[:n], tags[:n], [Segment(0, n, 0, "start", short.phases[0].world)]))
        refs.append(reference(name, seed, 0.5, stamp))
    return {
        "identical_preselection_ticks": shared,
        "metrics": measure(name, Performance(records, refs)),
        "per_seed": [measure(name, Performance([record], refs)) for record in records],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--builder-cache", type=Path)
    parser.add_argument("--control-cache", type=Path)
    args = parser.parse_args()
    stamp = _source_stamp()
    builder = args.builder_cache or cache("eyes", "eyes-builder", stamp)
    control = args.control_cache or cache("eyes:weights='random'", "eyes-control", stamp)
    rows = {life: compare(life, builder, control, stamp) for life in ("look", "look_twin")}
    data = {"brain": "eyes", "seeds": SEEDS, "scale": 0.5, "source": "full-run prefixes", "lives": rows}
    out = Path(__file__).with_name("paired-runs.json")
    draft = out.with_suffix(f".{os.getpid()}.tmp")
    draft.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    draft.replace(out)
    print(json.dumps(data, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
