"""Compare two bench result files life by life, with per-seed values where the file has them.

uv run python research/branches/1.1-experiments/compare.py research/results/planner.json research/results/steady.json
"""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
for life, rb in b["lives"].items():
    if life.startswith("exam"):
        continue
    ra = a["lives"].get(life)
    for key, vb in rb["metrics"].items():
        va = ra["metrics"].get(key) if ra else None
        seeds = rb.get("per_seed")
        per = ""
        if isinstance(seeds, list):
            per = "[" + " ".join(f"{s[key]:+.2f}" for s in seeds) + "]"
        elif isinstance(seeds, dict):
            per = "[" + " ".join(f"{s[key]:+.2f}" for s in seeds.values()) + "]"
        pa = f"{va:+.2f}" if va is not None else "  -  "
        print(f"{life:12s} {key:12s} {pa}  ->  {vb:+.2f} {per}")
    print(f"{'':12s} ms/tick      {ra['ms_per_tick'] if ra else '-'} -> {rb['ms_per_tick']}")
def shown(scores):  # never show exam numbers
    return {k: round(v, 2) for k, v in scores.items() if not k.startswith("exam")}


print("scores:", shown(a.get("scores", {})), "->", shown(b.get("scores", {})))
