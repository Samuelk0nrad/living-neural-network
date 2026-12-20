"""Summarise one or more scheduler result files: mean and per-seed metrics per (spec, life).

uv run python table.py OUT.jsonl [more.jsonl ...] [--curves]
"""

import json
import sys

import numpy as np

files = [a for a in sys.argv[1:] if not a.startswith("--")]
curves = "--curves" in sys.argv
rows = {}
for path in files:
    for line in open(path):
        r = json.loads(line)
        rows.setdefault((r["spec"], r["life"], r.get("scale", 1.0)), []).append(r)

lives_order = []
for (_, life, _) in rows:
    if life not in lives_order:
        lives_order.append(life)
for life in lives_order:
    print(f"\n## {life}")
    for (spec, l, scale), rs in rows.items():
        if l != life:
            continue
        rs = sorted(rs, key=lambda r: r["seed"])
        if any(r["metrics"] is None for r in rs):
            print(f"  {spec:60s} CRASH {[r.get('error', '')[-200:] for r in rs if r['metrics'] is None]}")
            continue
        parts = []
        for k in rs[0]["metrics"]:
            vals = [r["metrics"][k] for r in rs]
            parts.append(f"{k} {np.mean(vals):+.2f} [{' '.join(f'{v:+.2f}' for v in vals)}]")
        ms = np.mean([r.get("ms", 0) for r in rs])
        if any(r.get("pinned") for r in rs):
            parts.append("pinned [" + " ".join(f"{r.get('pinned', 0):.2f}" for r in rs) + "]")
        tag = f" x{scale:g}" if scale != 1.0 else ""
        print(f"  {spec:60s}{tag} n={len(rs)} " + "  ".join(parts) + f"  ({ms:.1f} ms)")
        if curves:
            for r in rs:
                print(f"      s{r['seed']} curve {r['curve_min']}")
                if any(r.get("pinned_min", [])):
                    print(f"         pinned {r['pinned_min']}")
