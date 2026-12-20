"""Re-run the two memory lives, checking the same behavior before replacing any scores.

    PYTHONPATH=. uv run python research/tools/refresh_memory.py --jobs 3 steady planner

The old windows cannot be recovered from 10-second curve bins. Keep the historical
metrics and scores in each file for interpreting older notes. Never touch builder
snapshots, or silently change the story of a different version of a brain.
"""

import argparse
import json
import os

from lab.bench import RESULTS, run
from lab.suite import MEMORY, properties


def refresh(name, jobs):
    path = RESULTS / f"{name}.json"
    original = path.read_text()
    data = json.loads(original)
    if data["scale"] != 1.0 or data["seeds"] != [0, 1, 2] or data["crashed"]:
        raise ValueError(f"{name} needs a complete three-seed run")
    old = data["lives"]
    if "held" in old["motor_flip"]["metrics"] and "a_held" in old["two_bodies"]["metrics"]:
        print(f"{name}: already refreshed", flush=True)
        return
    new = run(data["brain"], list(MEMORY), data["seeds"], jobs=jobs, resume=f"memory-v2-{name}")
    if new["crashed"]:
        raise RuntimeError(f"{name} crashed in {new['crashed']}")
    for life, measured in new["lives"].items():
        previous = old[life]
        if previous["curve"] != measured["curve"] or measured["faults"] != previous["faults"]:
            raise ValueError(f"{name}/{life}: behavior changed, leaving the published run alone")
        for key, value in previous["metrics"].items():
            if not key.endswith("kept") and value != measured["metrics"][key]:
                raise ValueError(f"{name}/{life}: {key} changed")
        if previous.get("per_seed"):
            for seed, row in enumerate(previous["per_seed"]):
                for key, value in row.items():
                    if not key.endswith("kept") and value != measured["per_seed"][seed][key]:
                        raise ValueError(f"{name}/{life}: {key} changed on seed {seed}")
    before = data["scores"]
    data["memory_v1"] = {
        "scores": {k: before[k] for k in ("memory", "overall") if k in before},
        "lives": {life: {k: old[life][k] for k in ("metrics", "per_seed") if k in old[life]} for life in MEMORY},
    }
    old.update(new["lives"])
    after = data["scores"] = properties({key: value["metrics"] for key, value in old.items()})
    for key in before.keys() - {"overall", "memory"}:
        if before[key] != after[key]:
            raise ValueError(f"{name}: {key} changed")
    if path.read_text() != original:
        raise RuntimeError(f"{name} changed during the run, refusing to overwrite it")
    draft = path.with_suffix(f".{os.getpid()}.tmp")
    draft.write_text(json.dumps(data, indent=1, allow_nan=False))
    draft.replace(path)
    print(f"{name}: verified trajectories. " + "  ".join(
        f"{k} {before[k]:.5f} -> {after[k]:.5f}" for k in ("memory", "overall") if k in before
    ), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    for name in args.names:
        refresh(name, args.jobs)
