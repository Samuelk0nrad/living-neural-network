"""The four rough lives beside the same bodies with exact senses, for a list of result files:

    PYTHONPATH=. uv run python research/tools/rough.py planner reflex steady

Prints the final performance (last 5 minutes, mean of the seeds) in each body, plain and rough.
"""
import json
import sys
from pathlib import Path

R = Path("research/results")
PAIRS = (("drone", "rough_drone"), ("arm", "rough_arm"), ("cartpole", "rough_cartpole"), ("pilot", "rough_pilot"))


def final(data, life):
    metrics = (data["lives"].get(life) or {}).get("metrics")
    return f"{metrics['final']:+.2f}" if metrics else "  –  "


print(f"{'':22s}" + "".join(f"{plain + ' / rough':>20s}" for plain, _ in PAIRS) + f"{'rough score':>14s}")
for name in sys.argv[1:]:
    data = json.loads((R / f"{name}.json").read_text())
    cells = "".join(f"{final(data, plain) + ' / ' + final(data, rough):>20s}" for plain, rough in PAIRS)
    score = data["scores"].get("rough")
    print(f"{name:22s}{cells}" + (f"{score:14.2f}" if score is not None else f"{'–':>14s}"))
