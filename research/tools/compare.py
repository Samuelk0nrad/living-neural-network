"""Compare the behavior in two bench results, excluding wall time.

    uv run python research/tools/compare.py steady-builder steady --verify

In verification mode the right run must cover the left one with the same brain,
scale and seeds. A newer run may add statistics. A memory metric using the old
30-second window cannot be compared to one using the new five-second window.
The remaining metrics, per-seed numbers, curves and diagnostics must agree.
"""

import argparse
import json
from pathlib import Path

R = Path("research/results")


def differences(a, b, verify=False):
    """Return individual mismatches and the names of rescored memory lives."""
    problems, rescored = [], []

    def compare(path, left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            for key, value in left.items():
                if key not in right:
                    problems.append(f"{path}.{key} is missing")
                else:
                    compare(f"{path}.{key}", value, right[key])
        elif isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                problems.append(f"{path} lengths differ ({len(left)}, {len(right)})")
            for i, (x, y) in enumerate(zip(left, right)):
                compare(f"{path}[{i}]", x, y)
        elif left != right:
            problems.append(f"{path} differs ({left!r}, {right!r})")

    if verify:
        for key in ("brain", "scale", "seeds"):
            compare(key, a[key], b[key])
        if a.get("world_stamp") and b.get("world_stamp"):
            compare("world_stamp", a["world_stamp"], b["world_stamp"])
        for name, result in (("original", a), ("repeat", b)):
            if result.get("crashed"):
                problems.append(f"{name} run crashed in {result['crashed']}")
            for life, row in result["lives"].items():
                if row.get("errors") or row.get("metrics") is None or row.get("faults"):
                    problems.append(f"{name} run has errors or invalid commands in {life}")
        if not a["lives"]:
            problems.append("empty original run")

    for name, old in a["lives"].items():
        if name not in b["lives"]:
            if verify:
                problems.append(f"{name} was not repeated")
            continue
        new = b["lives"][name]
        m1, m2 = old["metrics"] or {}, new["metrics"] or {}
        held = {"two_bodies": "a_held", "motor_flip": "held"}.get(name)
        changed = held and (held in m1) != (held in m2)
        if changed:
            rescored.append(name)

        def stable(row):
            if not changed or row is None:
                return row
            return {k: v for k, v in row.items() if not k.endswith(("kept", "held"))}

        compare(f"{name}.metrics", stable(old["metrics"]), stable(new["metrics"]))
        if old.get("per_seed") is not None:
            compare(f"{name}.per_seed", [stable(row) for row in old["per_seed"]],
                    [stable(row) for row in new.get("per_seed") or []])
        if verify:
            for field in ("curve", "marks", "faults", "jerk", "errors", "prediction_skill",
                          "stats", "stats_per_seed", "flight_per_seed"):
                if field in old:
                    if field not in new:
                        problems.append(f"{name}.{field} is missing")
                    else:
                        compare(f"{name}.{field}", old[field], new[field])
    return problems, rescored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original")
    parser.add_argument("repeat")
    parser.add_argument("--verify", action="store_true", help="require an exact repeat and exit nonzero on any failure")
    args = parser.parse_args()
    runs = []
    for name in (args.original, args.repeat):
        data = json.loads((R / f"{name}.json").read_text())
        runs.append(data)
        print(f"{name}: {data['brain']} seeds {data['seeds']} scale {data['scale']}, {len(data['lives'])} lives")
    a, b = runs
    shared = a["lives"].keys() & b["lives"].keys()
    problems, rescored = differences(a, b, args.verify)
    for problem in problems[:30]:
        print(" ", problem)
    if len(problems) > 30:
        print(f"  ... and {len(problems) - 30} more")
    if rescored:
        print("  Different memory windows. Excluded only kept and held in " + ", ".join(rescored))
    print(f"{len(shared)} shared lives, {len(problems)} differences")
    if args.verify and problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
