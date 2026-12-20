"""Measure how much of a collision could still be changed at known lead times.

This is an offline upper bound. Both the timing and the best choice use the
future. No timing information is available to the controllers under test.

    PYTHONPATH=. uv run python research/tools/flight_timing.py --run 0 1 2
    PYTHONPATH=. uv run python research/tools/flight_timing.py --show 3 4 5
"""

import argparse
from collections import Counter, defaultdict
import json

import numpy as np

from research.tools.flight_actions import DT, PUSH, STEPS, SAVE, course, probes, summarize
from research.tools.flight_paths import nearest


LEADS = tuple(round(t / DT) for t in (.5, 1, 2, 3))
EXTRA = round(1 / DT)


def incidents(movie):
    """Match the same crashes at every lead. Keep shorter flights separate."""
    launches = 0
    down = False
    mid = movie["ticks"] // 2
    starts = {}
    for frame in movie["frames"]:
        tick = frame["tick"]
        if down and not frame["down"]:
            launches = tick
        if not down and frame["down"] and mid < tick <= movie["ticks"] - (STEPS - min(LEADS)):
            available = tick - max(launches, mid)
            paired = available >= max(LEADS)
            for lead in LEADS if paired else LEADS[:1]:
                if available < lead:
                    continue
                start = tick - lead
                if start in starts:
                    raise ValueError("A probe cannot span two launches")
                starts[start] = dict(impact=tick, lead=lead, paired=paired)
        down = frame["down"]
    return starts


def run(seed):
    ident, movie = course(seed)
    starts = incidents(movie)
    rows = probes(movie, starts, track_until_impact=True)
    for row in rows:
        row.update(starts[row["tick"]])
        if row["outcomes"]["continue"]["first"] != row["lead"]:
            raise ValueError("A natural crash happened at an unexpected time")
    return dict(seed=seed, replay=ident, dt=DT, lead_ticks=LEADS, push_ticks=PUSH,
                window_ticks=STEPS, checked_ticks=len(rows) * STEPS, windows=rows)


def assess(rows, lead):
    """All baselines crash. Count a rescue only if it lasts one more second."""
    horizon = (lead + EXTRA) * DT
    best = [max(value["max_distance"] for key, value in row["outcomes"].items()
                if key != "continue") for row in rows]
    unavailable = sum(row["outcomes"]["release"]["modified_ticks"] == 0 for row in rows)
    avoid = {k: summarize(rows, k, horizon)["prevented"] for k in rows[0]["outcomes"]}
    return dict(total=len(rows), unavailable=unavailable, median=float(np.median(best)),
                preventable=summarize(rows, "any_clear", horizon)["prevented"], avoided=avoid)


def surfaces(movie, windows):
    """Count each actual impact once, even when it was tested at four lead times."""
    tags = {row["impact"]: row["paired"] for row in windows}
    counts = Counter((tags[f["tick"]], nearest(f, movie["room"]))
                     for f in movie["frames"] if f["tick"] in tags)
    if counts.total() != len(tags):
        raise ValueError("Missing or repeated impact frame")
    return counts


def show(runs):
    grouped = defaultdict(list)
    for run in runs:
        for row in run["windows"]:
            grouped[(row["paired"], row["lead"])].append(row)
    print("| Flights | Lead | Impacts | No request accepted | Median best displacement (m) | Release "
          "| Opposite | Random | Reverse | Shuffle | Best per impact |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for paired, lead in sorted(grouped):
        s = assess(grouped[(paired, lead)], lead)
        counts = " | ".join(str(s["avoided"][k]) for k in
                            ("release", "opposite", "random", "reverse_order", "shuffled_order"))
        print(f"| {'Matched' if paired else 'Short'} | {lead * DT:g} s | {s['total']} | {s['unavailable']} "
              f"| {s['median']:.4f} | {counts} | {s['preventable']} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=int, nargs="+")
    mode.add_argument("--show", type=int, nargs="+")
    args = parser.parse_args()
    runs = []
    counts = Counter()
    for seed in args.run or args.show:
        path = SAVE / f"flight-timing-{seed}.json"
        if args.run:
            result = run(seed)
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
            tmp.replace(path)
        else:
            result = json.loads(path.read_text())
        ident, movie = course(seed)
        starts = incidents(movie)
        if (result["seed"] != seed or result["replay"] != ident or result["dt"] != DT
                or tuple(result["lead_ticks"]) != LEADS or result["push_ticks"] != PUSH
                or result["window_ticks"] != STEPS or result["checked_ticks"] != len(result["windows"]) * STEPS
                or [row["tick"] for row in result["windows"]] != sorted(starts)
                or any(row["outcomes"]["continue"]["first"] != row["lead"] or
                       any(row[k] != expected for k, expected in starts[row["tick"]].items())
                       for row in result["windows"])):
            raise ValueError("Incorrect flight, times or coverage")
        counts.update(surfaces(movie, result["windows"]))
        runs.append(result)
    show(runs)
    for paired, title in ((False, "Short"), (True, "Matched")):
        print(title, {k: counts[paired, k] for k in ("floor", "obstacle", "wall", "ceiling", "ambiguous")})


if __name__ == "__main__":
    main()
