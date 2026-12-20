"""Split measured crashes by time since launch, including across half-time.

    PYTHONPATH=. uv run python research/tools/flight_recovery.py reflex2-tumble reflex2-tumble-fresh

Only the observer can see the instant the simulator puts the drone back.
This tool needs the transition frames, but never the learner's internals.
"""

import argparse
from collections import Counter
import json
import math

from research.tools.flight_paths import ROOT, load_recording, nearest


def recoveries(movie, late=True):
    """Track every transition before discarding events outside the chosen window.

    Early means strictly less than three seconds after the launch tick.
    Count a new launch in the denominator only once we know the outcome.
    A relaunch at the very end with no subsequent contact is censored.
    """
    dt, ticks = movie["dt"], movie["ticks"]
    first = ticks // 2 + 1 if late else 1
    counts = Counter()
    start = 0  # Initial birth is a flight but is not a relaunch.
    last = crashes = chain = previous = 0
    early = False
    for frame in movie["frames"]:
        tick = frame["tick"]
        if not (last < tick <= ticks and tick - last <= 5) or (last == 0 and tick != 1):
            raise ValueError("Missing or out-of-order flight samples")
        last = tick
        hit = start is not None and frame["down"]
        if frame["crashes"] != crashes + int(hit):
            raise ValueError("Crash transition disagrees with the simulator")
        if hit:
            crashes += 1
            age = (tick - start) * dt
            short = age < 3
            if tick >= first:
                counts["impacts"] += 1
                counts["early" if short else "later"] += 1
                kind = nearest(frame, movie["room"])
                counts[("early_" if short else "later_") + kind] += 1
                if start >= first:
                    counts["failed" if short else "survived"] += 1
                    chain = chain + 1 if short else 0
                    counts["longest_chain"] = max(counts["longest_chain"], chain)
                    if previous >= first:
                        counts["after_early" if early else "after_later"] += 1
                        counts["repeat_early" if early else "new_early"] += int(short)
            previous, early = tick, short
            start = None
        elif start is None and not frame["down"]:
            start = tick
            if tick >= first:
                counts["relaunches"] += 1

    if start is not None and start >= first:
        if (ticks - start) * dt < 3:
            counts["censored"] += 1
        else:
            counts["survived"] += 1
            if previous >= first:
                counts["after_early" if early else "after_later"] += 1
    expected = movie["summary"]["last_half_crashes" if late else "crashes"]
    if last != ticks or counts["impacts"] != expected or crashes != movie["summary"]["crashes"]:
        raise ValueError("Inconsistent crash totals or end of film")
    if counts["relaunches"] != counts["failed"] + counts["survived"] + counts["censored"]:
        raise ValueError("Unaccounted relaunch")
    return counts


def recordings(names):
    seen = set()
    for name in names:
        data = json.loads((ROOT / "results" / f"{name}.json").read_text())
        found = False
        for life, row in data["lives"].items():
            if not row.get("replay_per_seed"):
                continue
            found = True
            for seed, key, summary in zip(data["seeds"], row["replay_per_seed"], row["flight_per_seed"], strict=True):
                film = load_recording(key)
                identity = (data["brain"], life, seed)
                if (film["brain"], film["life"], film["seed"]) != identity or film["summary"] != summary:
                    raise ValueError("Flight and result disagree")
                if identity in seen or not math.isclose(film["dt"] * film["ticks"], 1200 * data["scale"],
                                                        abs_tol=film["dt"] / 2):
                    raise ValueError("Duplicate or incompatible flight")
                seen.add(identity)
                yield identity, film
        if not found:
            raise ValueError(f"{name} has no recorded flights")


def report(names, late=True, by_seed=False):
    rows = {}
    for (brain, life, seed), film in recordings(names):
        counts = recoveries(film, late)
        key = (brain, life, str(seed) if by_seed else "all")
        total = rows.setdefault(key, Counter())
        chain = max(total["longest_chain"], counts["longest_chain"])
        total.update(counts)
        total["longest_chain"] = chain

    print("Second half" if late else "Whole flight")
    print("| Controller | Life | Seeds | Under 3 s | Later | Failed / observed relaunches |"
          " Censored | Longest chain | After early | After later |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for (brain, life, seeds), row in rows.items():
        print(f"| `{brain}` | {life} | {seeds} | {row['early']} | {row['later']} |"
              f" {row['failed']}/{row['relaunches'] - row['censored']} | {row['censored']} |"
              f" {row['longest_chain']} | {row['repeat_early']}/{row['after_early']} |"
              f" {row['new_early']}/{row['after_later']} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--whole", action="store_true")
    parser.add_argument("--by-seed", action="store_true")
    args = parser.parse_args()
    report(args.names, not args.whole, args.by_seed)
