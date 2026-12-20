"""Audit measured flights without running or changing a controller.

    PYTHONPATH=. uv run python research/tools/flight_paths.py reflex2-tumble

The result file is authoritative for counts. Distances use recorded views,
rounded to millimetres and sampled at 10 Hz plus event frames. Short visits
between samples can be missed. Never pass any of this information to a brain.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from lab.worlds.quad import clearance


ROOT = Path(__file__).resolve().parents[1]


def load_recording(key):
    if not re.fullmatch(r"[a-f0-9]{64}", key):
        raise ValueError("Invalid flight key")
    data = (ROOT / "flights" / f"{key}.json.gz").read_bytes()
    if hashlib.sha256(data).hexdigest() != key:
        raise ValueError(f"Damaged recording {key}")
    return json.loads(gzip.decompress(data))


def nearest(frame, room):
    """Closest type of surface at a crash, allowing for rounding."""
    lo, hi = np.array(room["room"]).reshape(2, 3)
    p = np.array(frame["pos"])
    boxes = np.array(room["boxes"]).reshape(-1, 2, 3)
    cylinders = np.array(room["cylinders"]).reshape(-1, 5)
    distances = {
        "floor": p[2] - lo[2],
        "ceiling": hi[2] - p[2],
        "wall": min(*(p - lo)[:2], *(hi - p)[:2]),
        "obstacle": clearance(p, boxes, cylinders, room=False)[0],
    }
    a, b = sorted(distances, key=distances.get)[:2]
    if distances[a] > room["radius"] + .003:
        raise ValueError("A crash was recorded away from any surface.")
    return "ambiguous" if distances[b] - distances[a] <= .003 else a


def audit(film, late=False):
    first = film["ticks"] // 2 + 1 if late else 1
    counts = Counter()
    previous = None
    episode = None
    seen = []
    for frame in film["frames"]:
        changed = previous is not None and frame["target"] != previous["target"]
        won = frame["reached"] > (previous["reached"] if previous else 0)
        crashed = frame["crashes"] > (previous["crashes"] if previous else 0)
        if frame["tick"] >= first:
            if won:
                counts["targets"] += 1
            if crashed:
                counts["crashes"] += 1
                counts[nearest(frame, film["room"])] += 1
        if won and not changed:
            raise ValueError("The target hit has no preceding target.")
        if previous is None or changed:
            # Include only targets both introduced and resolved in this window.
            # Count hits and crashes above for the whole window, including hits
            # on a target already present at the midpoint.
            if episode is not None and episode["tick"] >= first:
                episode["won"] = won
                seen.append(episode)
            episode = {"tick": frame["tick"], "distance": math.inf, "near": 0.0}
        if not frame["down"]:
            episode["distance"] = min(episode["distance"], math.dist(frame["pos"], frame["target"]))
            episode["near"] = max(frame["near"], episode["near"])
        previous = frame
    for key in ("targets", "crashes"):
        expected = film["summary"][("last_half_" if late else "") + key]
        if counts[key] != expected:
            raise ValueError(f"{key} count disagrees with the simulator")
    counts.update({
        "resolved": len(seen),
        "within_1m": sum(x["distance"] <= 1 or x["won"] for x in seen),
        "entered": sum(x["near"] > 0 or x["won"] for x in seen),
        "held_half_s": sum(x["near"] >= .5 or x["won"] for x in seen),
        "won": sum(x["won"] for x in seen),
    })
    return counts


def report(name):
    data = json.loads((ROOT / "results" / f"{name}.json").read_text())
    print(f"\n### `{name}`\n")
    labels = {
        "targets": "Hits", "crashes": "Crashes", "floor": "Floor", "ceiling": "Ceiling", "wall": "Wall",
        "obstacle": "Obstacle", "ambiguous": "Unclear", "resolved": "Resolved", "within_1m": "≤1 m",
        "entered": "In zone", "held_half_s": "Held 0.5 s", "won": "Held 1 s",
    }
    print("| Life | Seeds | Window | " + " | ".join(labels.values()) + " |")
    print("|" + "---|" * (3 + len(labels)))
    found = False
    for life, row in data["lives"].items():
        if not row.get("replay_per_seed"):
            continue
        found = True
        totals = [Counter(), Counter()]
        for seed, key, counts in zip(data["seeds"], row["replay_per_seed"], row["flight_per_seed"], strict=True):
            movie = load_recording(key)
            if (movie["life"], movie["seed"], movie["brain"], movie["summary"]) != (life, seed, data["brain"], counts):
                raise ValueError("Recording and measurement have different identities or outcomes.")
            for i, total in enumerate(totals):
                total.update(audit(movie, late=bool(i)))
        for window, total in zip(("Whole", "Second half"), totals):
            seeds = ", ".join(map(str, data["seeds"]))
            print(f"| {life} | {seeds} | {window} | " + " | ".join(str(total[k]) for k in labels) + " |")
    if not found:
        raise ValueError(f"{name} has no recorded flights")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    for name in parser.parse_args().names:
        report(name)
