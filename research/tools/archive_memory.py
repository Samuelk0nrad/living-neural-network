"""Recompute the current memory metrics directly from the saved 19 December traces.

    PYTHONPATH=. uv run python research/tools/archive_memory.py steady planner reinforcer

This check runs no controller and never edits a result. The archived records
do not include the separate prediction errors, motor traces or wall times.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lab.bench import RESULTS, _source_stamp
from lab.life import Record, Segment
from lab.suite import MEMORY, Performance, measure, properties, segment_means

DATA = Path(__file__).parent / "data"


def rebuild(name, result):
    if result["brain"] != name or result["scale"] != 1 or result["seeds"] != [0, 1, 2]:
        raise ValueError(f"{name} does not match the archived experiment")
    restored = {}
    with np.load(DATA / f"memory-{name}.npz") as traces, np.load(DATA / "memory-references.npz") as refs:
        if str(refs["stamp"]) != _source_stamp():
            raise ValueError("The simulation source no longer matches these reference traces.")
        for life in MEMORY:
            records, references = [], []
            for seed in result["seeds"]:
                key = f"{life}/{seed}/"
                bounds = traces[key + "bounds"]
                np.testing.assert_array_equal(bounds, refs[key + "bounds"])
                segments = [Segment(int(a), int(b), i, "recorded", "") for i, (a, b) in enumerate(bounds)]
                valence = traces[key + "valence"]
                tags = np.zeros(len(valence), dtype=np.uint8)
                records.append(Record(valence, tags, segments))
                references.append({
                    policy: segment_means(Record(refs[key + policy], tags, segments), seconds=True)
                    for policy in ("expert", "random", "still")
                })
            p = Performance(records, references)
            previous = result["lives"][life]
            if p.curve() != previous["curve"]:
                raise ValueError(f"{name}/{life} has different trajectories")
            rows = [measure(life, p)] + [measure(life, Performance([r], references)) for r in records]
            for i, old in enumerate([previous["metrics"], *(previous.get("per_seed") or [])]):
                for metric, value in old.items():
                    if metric.endswith("kept") and metric[:-4] + "held" not in old:
                        continue
                    if rows[i][metric] != value:
                        raise ValueError(f"{name}/{life} row {i} disagrees on {metric}: {rows[i][metric]} vs {value}")
            restored[life] = {"metrics": rows[0], "per_seed": rows[1:]}
    return restored


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=("steady", "planner", "reinforcer"))
    args = parser.parse_args()
    for name in args.names:
        data = json.loads((RESULTS / f"{name}.json").read_text())
        rebuilt = rebuild(name, data)
        print(name, "verified all curves and comparable measurements")
        for life, row in rebuilt.items():
            print(f"  {life} " + " ".join(
                f"{key} {v:.5f}" for key, v in row["metrics"].items() if key.endswith(("kept", "held"))
            ))
        print(f"  memory {properties({life: row['metrics'] for life, row in rebuilt.items()})['memory']:.5f}")
