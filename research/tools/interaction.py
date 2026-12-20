"""Measure two additions separately and together on the same lives.

    PYTHONPATH=. uv run python research/tools/interaction.py planner-controls steady reflex2 reflex2-steady
    PYTHONPATH=. uv run python research/tools/interaction.py steady belief-steady echo echo-belief

A negative interaction can arise from a ceiling. Compare the combination
with each component, on every seed, before concluding that they interfere.
"""

import argparse
import json
from statistics import mean

from research.tools.paired import RESULTS, paired


def interaction(base, first, second, both, *, lives=None, seeds=None, metric="final"):
    cells = (base, first, second, both)
    stamps = {r["world_stamp"] for r in cells if r.get("world_stamp")}
    if len(stamps) > 1:
        raise ValueError("The simulation source changed across these four runs.")
    if lives is None:
        lives = [life for life in base["lives"] if not life.startswith("exam_")
                 and all(metric in (r["lives"].get(life, {}).get("metrics") or {}) for r in cells)]
    if not lives or len(lives) != len(set(lives)):
        raise ValueError("Supply unique, shared lives with that metric.")
    # Pair before averaging. A common starting seed includes the same body,
    # wiring and target stream. Later movements can of course diverge.
    left = paired(base, first, lives, seeds, metric)
    right = paired(base, second, lives, seeds, metric)
    after_left = paired(first, both, lives, seeds, metric)
    after_right = paired(second, both, lives, seeds, metric)
    rows = {}
    for life in lives:
        a, b, ab, ba = (r[life] for r in (left, right, after_left, after_right))
        diff = [u - v for u, v in zip(ba["deltas"], a["deltas"], strict=True)]
        rows[life] = dict(base=a["before"], first=a["after"], second=b["after"], both=ab["after"],
                          interaction=mean(diff), per_seed=diff, vs_first=ab["deltas"], vs_second=ba["deltas"])
    return rows


def table(base, first, second, both, **kwargs):
    rows = interaction(base, first, second, both, **kwargs)
    seeds = kwargs.get("seeds") or base["seeds"]
    description = ", ".join(f"{letter} = `{cell['brain']}`" for letter, cell in
                            zip(("Base", "A", "B", "A+B"), (base, first, second, both), strict=True))
    out = [description + ".", "", f"Mean per-seed `{kwargs.get('metric', 'final')}`. "
           f"Changes in seed order {seeds}. Reference cohort {base['seeds']}. Duration ×{base['scale']:g}.", "",
           "| Life | Base | A | B | A+B | Interaction | A+B vs A | A+B vs B |",
           "|---|---:|---:|---:|---:|---:|---|---|"]
    for name, row in rows.items():
        scores = " | ".join(f"{row[k]:+.3f}" for k in ("base", "first", "second", "both", "interaction"))
        changes = [" ".join(f"{x:+.3f}" for x in row[key]) for key in ("vs_first", "vs_second")]
        out.append(f"| `{name}` | {scores} | {changes[0]} | {changes[1]} |")
    out.extend(["", "Interaction is the effect of A with B minus the effect of A without B."])
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs=4, metavar="RESULT", help="base, A, B and combined result names")
    parser.add_argument("--lives", help="comma-separated, default all shared public lives")
    parser.add_argument("--metric", default="final")
    parser.add_argument("--seeds", help="comma-separated subset of shared seeds")
    args = parser.parse_args()
    try:
        results = [json.loads((RESULTS / f"{name}.json").read_text()) for name in args.names]
        print(table(*results, lives=args.lives.split(",") if args.lives else None,
                    seeds=list(map(int, args.seeds.split(","))) if args.seeds else None, metric=args.metric))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
