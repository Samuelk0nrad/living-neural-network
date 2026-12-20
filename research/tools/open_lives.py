"""Export the public part of a reference run for new builders.

    PYTHONPATH=. uv run python research/tools/open_lives.py steady planner

Select whole development cohorts only. Removing individual seeds after
scoring would retain the reference scale of the larger group.
"""

import argparse
import json
import os
from pathlib import Path
import re

from lab.bench import CACHE, RESULTS, choose_lives
from lab.suite import properties


def public(data):
    if data["seeds"] != [0, 1, 2]:
        raise ValueError("A public baseline needs development seeds 0, 1 and 2 only.")
    names = choose_lives("all,camera")
    lives = {name: data["lives"][name] for name in names if name in data["lives"]}
    if not lives or any(not row["metrics"] or row.get("errors") or row.get("faults") for row in lives.values()):
        raise ValueError("The public baseline needs a successful public measurement.")
    result = {k: data[k] for k in ("brain", "scale", "seeds", "world_stamp") if k in data}
    metrics = {k: row["metrics"] for k, row in lives.items()}
    if any(key.endswith("kept") and key[:-4] + "held" not in row for row in metrics.values() for key in row):
        raise ValueError("Refresh the legacy memory windows before exporting this baseline.")
    return {**result, "lives": lives, "scores": properties(metrics), "crashed": []}


def export(name):
    if not re.fullmatch(r"[\w.-]+", name) or name in (".", ".."):
        raise ValueError("Choose a result file name without its directory.")
    result = public(json.loads((RESULTS / f"{name}.json").read_text()))
    folder = CACHE / "open"
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / f"{name}.json"
    draft = dest.with_suffix(f".{os.getpid()}.tmp")
    draft.write_text(json.dumps(result, indent=1, allow_nan=False))
    draft.replace(dest)
    print(f"{name} · {len(result['lives'])} public lives · {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    for name in parser.parse_args().names:
        export(name)
