"""Summarise the JSONL records, grouping only matching seeds and durations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def series(rows, key):
    return [r[key] for r in rows]


def report(path):
    groups = defaultdict(list)
    for r in map(json.loads, path.read_text().splitlines()):
        name = r["life"] if "life" in r else r["body"]
        setting = r["spec"] if "spec" in r else r["profile"]
        groups[setting, name].append(r)
    print(path.name)
    for (spec, name), rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["seed"])
        assert len(rows) == len(set(series(rows, "seed")))
        for key in ("scale", "metric", "seconds", "minutes", "variant"):
            if key in rows[0]:
                assert len(set(series(rows, key))) == 1
        print(f"  {spec:46s} {name:16s} ", end="")
        if "profile" in rows[0]:
            for model in ("steady", "echo"):
                print(f"{model} {mean(s[model]['last'] for s in rows):+.3f} ", end="")
            print(f"active {mean(s['echo']['steering'] for s in rows):.3f}")
            continue
        if "comparison" in rows[0]:
            print("probes", sum(series(rows, "total")))
            for span in rows[0]["comparison"]:
                sets = [r["comparison"][span] for r in rows]
                pairs = sum(series(sets, "pairs"))
                decided = sum(r.get("ranking_pairs", 0) for r in sets)
                print(f"    span {span:2s}  n={pairs:4d}, ranked={decided:4d}", end="")
                for key in ("relative", "ordering"):
                    for model in ("parent", "echo"):
                        values = [s[model][key] for s in sets if model in s and s[model][key] is not None]
                        if values:
                            print(f"  {model} {key} {mean(values):.3f}", end="")
                print()
            continue
        keys = (("before", "first", "after", "last") if "before" in rows[0] else
                ("mean", "p95", "after_10s") if "p95" in rows[0] else ("first", "learn", "last"))
        print("  ".join(f"{key} {mean(series(rows, key)):+.3f}" for key in keys), end="")
        if "short" in rows[0]:
            split = len(rows[0]["short"]) // 2
            for block in (slice(None, split), slice(split, None)):
                fraction = mean(x for row in rows for x in row["short"][block])
                print(f"  short {fraction:.3f}", end="")
        print("   " + " / ".join(f"s{r['seed']} {r[keys[-1]]:+.3f}" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    for path in p.parse_args().paths:
        report(path)
