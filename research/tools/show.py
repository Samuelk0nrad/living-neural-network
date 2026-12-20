"""Print result files as tables:

    PYTHONPATH=. uv run python research/tools/show.py planner steady ...
    PYTHONPATH=. uv run python research/tools/show.py --wide planner steady ...   # one column per brain
    PYTHONPATH=. uv run python research/tools/show.py --seeds steady              # every seed alone
"""
import json
import sys
from pathlib import Path

R = Path("research/results")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
data = {name: json.loads((R / f"{name}.json").read_text()) for name in args}

if "--wide" in sys.argv:
    rows = []
    for d in data.values():
        for life, v in d["lives"].items():
            for key in v["metrics"] or {}:
                if (life, key) not in rows:
                    rows.append((life, key))
    print(f"{'':26s}" + "".join(f"{n[:12]:>13s}" for n in data))
    for life, key in rows:
        cells = []
        for d in data.values():
            m = (d["lives"].get(life) or {}).get("metrics") or {}
            cells.append(f"{m[key]:+13.2f}" if key in m else f"{'':13s}")
        print(f"{life:13s}{key:13s}" + "".join(cells))
    keys = []
    for d in data.values():
        keys += [k for k in d["scores"] if k not in keys]
    for key in keys:
        print(f"{key:26s}" + "".join(f"{d['scores'][key]:13.2f}" if key in d["scores"] else f"{'':13s}" for d in data.values()))
    print(f"{'ms/tick (max life)':26s}" + "".join(f"{max(v['ms_per_tick'] for v in d['lives'].values()):13.2f}" for d in data.values()))
else:
    for name, d in data.items():
        print(f"\n{name}: {d['brain']}  seeds {d['seeds']}  scale {d['scale']}  crashed {d.get('crashed')}")
        for life, v in d["lives"].items():
            if v["metrics"] is None:
                print(f"  {life:12s} CRASHED {v['errors'][0].strip().splitlines()[-1][:120]}")
                continue
            extra = f"   [{v['ms_per_tick']:.2f} ms"
            if v.get("prediction_skill") is not None:
                extra += f", prediction {v['prediction_skill']:+.2f}"
            if v.get("faults"):
                extra += f", {v['faults']} bad commands"
            print(f"  {life:12s} " + "  ".join(f"{k} {x:+.2f}" for k, x in v["metrics"].items()) + extra + "]")
            if "--seeds" in sys.argv:
                for seed, alone in zip(d["seeds"], v.get("per_seed") or []):
                    print(f"  {'':12s} seed {seed}: " + "  ".join(f"{k} {x:+.2f}" for k, x in alone.items()))
        print("  " + "  ".join(f"{k} {x:.2f}" for k, x in d["scores"].items()))
