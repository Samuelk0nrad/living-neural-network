"""Merge a run on extra lives into a brain's result file and recompute the scores:

    PYTHONPATH=. uv run python research/tools/merge.py spiker spiker-newlives
"""
import json
import sys
from pathlib import Path

from lab.suite import LIVES, properties

R = Path("research/results")
base_name, extra_name = sys.argv[1:3]
base = json.loads((R / f"{base_name}.json").read_text())
extra = json.loads((R / f"{extra_name}.json").read_text())
assert base["seeds"] == extra["seeds"], (base["seeds"], extra["seeds"])
assert base["scale"] == extra["scale"] == 1.0, (base["scale"], extra["scale"])
assert base["brain"] == extra["brain"], (base["brain"], extra["brain"])
lives = {**base["lives"], **extra["lives"]}
base["lives"] = {name: lives[name] for name in LIVES if name in lives}
assert len(base["lives"]) == len(lives), set(lives) - set(LIVES)
crashed = [life for life, d in base["lives"].items() if not d["metrics"]]
assert not crashed, f"crashed lives need zero metrics by hand: {crashed}"
base["scores"] = properties({life: d["metrics"] for life, d in base["lives"].items()})
base["crashed"] = crashed
(R / f"{base_name}.json").write_text(json.dumps(base, indent=1))
print(len(base["lives"]), "lives;", "  ".join(f"{k} {v:.2f}" for k, v in base["scores"].items()))
