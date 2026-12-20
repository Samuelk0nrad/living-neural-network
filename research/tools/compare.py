"""Compare two result files life by life, to see whether a run was reproduced:

    PYTHONPATH=. uv run python research/tools/compare.py steady-builder steady

Prints every number that differs and the largest difference. Results are deterministic,
so the same code on the same lives and seeds has to give a difference of exactly 0.
"""
import json
import sys
from pathlib import Path

R = Path("research/results")
a_name, b_name = sys.argv[1:3]
a, b = (json.loads((R / f"{name}.json").read_text()) for name in (a_name, b_name))
print(f"{a_name}: {a['brain']} seeds {a['seeds']} scale {a['scale']}, {len(a['lives'])} lives")
print(f"{b_name}: {b['brain']} seeds {b['seeds']} scale {b['scale']}, {len(b['lives'])} lives")
shared = [life for life in a["lives"] if life in b["lives"]]
worst, differing = 0.0, 0
for life in shared:
    ma, mb = a["lives"][life]["metrics"], b["lives"][life]["metrics"]
    if ma is None or mb is None:
        print(f"  {life:14s} crashed in {a_name if ma is None else b_name}")
        continue
    for key in ma:
        gap = abs(ma[key] - mb.get(key, float("nan")))
        if not gap == 0:
            differing += 1
            worst = max(worst, gap) if gap == gap else float("inf")
            print(f"  {life:14s} {key:12s} {ma[key]:+.4f}  {mb.get(key, float('nan')):+.4f}")
only = [life for life in a["lives"] if life not in b["lives"]]
print(f"{len(shared)} shared lives, {differing} numbers differ, largest difference {worst:.2g}"
      + (f"; only in {a_name}: {', '.join(only)}" if only else ""))
