"""Build one result file from two runs of the same brain on different lives.

    PYTHONPATH=. uv run python research/branches/1.4-experiments/combine.py <base> <extra> <out> [check-life ...]

Lives in <extra> replace those in <base>; the scores are recomputed. Both runs must be
full length with the same seeds and the same brain spec. Every <check-life> must be in
both files with exactly the same per-seed numbers: that shows the code behind <extra>
computes the same as the code behind <base> where it should (here: `belief` version 6
differs from version 5 only on exact repeats of a noisy wire, which only the sonar lives
have).
"""

import json
import sys
from pathlib import Path

from lab.suite import LIVES, properties

R = Path("research/results")
base_name, extra_name, out_name, *checks = sys.argv[1:]
base = json.loads((R / f"{base_name}.json").read_text())
extra = json.loads((R / f"{extra_name}.json").read_text())
assert base["seeds"] == extra["seeds"] and base["scale"] == extra["scale"] == 1.0
assert base["brain"] == extra["brain"], (base["brain"], extra["brain"])
for life in checks:
    a, b = base["lives"][life], extra["lives"][life]
    assert a["per_seed"] == b["per_seed"], f"{life} differs: {a['per_seed']} vs {b['per_seed']}"
    print(f"{life}: identical in both runs")
lives = {**base["lives"], **extra["lives"]}
out = dict(base)
out["lives"] = {name: lives[name] for name in LIVES if name in lives}
out["scores"] = properties({life: d["metrics"] for life, d in out["lives"].items()})
out["crashed"] = [life for life, d in out["lives"].items() if not d["metrics"]]
out["combined_from"] = {"base": base_name, "extra": extra_name, "lives_from_extra": sorted(extra["lives"])}
(R / f"{out_name}.json").write_text(json.dumps(out, indent=1))
print(f"{out_name}: {len(out['lives'])} lives;", "  ".join(f"{k} {v:.2f}" for k, v in out["scores"].items()))
