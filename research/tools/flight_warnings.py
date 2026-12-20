"""Passive warning diagnostic for the clean flight replays.

    PYTHONPATH=. uv run python research/tools/flight_warnings.py reflex2-tumble

The controller never runs here. True hits label the test. Only past and
present ray readings enter a warning. A warning does not imply the brain
can identify a useful correction or has enough time to execute it.
"""

import argparse
from dataclasses import dataclass
import json

import numpy as np

from research.tools.flight_paths import ROOT, load_recording, nearest


@dataclass
class Trial:
    seed: int
    seconds: np.ndarray
    scores: dict[str, np.ndarray]
    midpoint: float
    end: float
    impacts: np.ndarray
    objects: np.ndarray


def signals(film):
    if film["life"] not in ("pilot", "course"):
        raise ValueError("Only clean flight sensors can be reconstructed from a replay.")
    dt = film["dt"]
    period = 5 * dt
    views = [x for x in film["frames"] if x["tick"] % 5 == 0]
    if [x["tick"] for x in views] != list(range(5, film["ticks"] + 1, 5)):
        raise ValueError("The fixed-rate samples are incomplete.")
    air = np.array([not x["down"] for x in views], dtype=bool)
    sample = np.arange(2, len(views))
    sample = sample[air[2:] & air[1:-1] & air[:-2]]
    seconds = (sample + 1) * period
    # A range ray in a view is measured from the centre. The actual
    # proximity reading is measured from the surface, then inverted.
    room = film["room"]
    rays = np.array([x["rays"] for x in views])
    reading = (room["range"] - rays) / (room["range"] - room["radius"])
    now, old = reading[sample], reading[sample - 2]
    peak, past = now.max(axis=1), old.max(axis=1)
    factor = .5 / (2 * period)
    scores = {
        "Nearest": peak,
        "Peak with change": peak + factor * np.maximum(peak - past, 0),
        "Each ray with change": (now + factor * np.maximum(now - old, 0)).max(axis=1),
    }

    # An old reading can carry persistent information about the same room.
    # Use it as a causal timing control. A down state never issues an alert.
    lag = round(15 / period)
    delayed = np.full(len(views), -np.inf)
    delayed[sample] = peak
    scores["Nearest 15 s earlier"] = np.where(sample >= lag, delayed[np.maximum(0, sample - lag)], -np.inf)
    crashes = np.array([0] + [x["crashes"] for x in film["frames"]])
    if np.any((np.diff(crashes) < 0) | (np.diff(crashes) > 1)) or crashes[-1] != film["summary"]["crashes"]:
        raise ValueError("Incomplete crash history")
    hits = [film["frames"][i] for i in np.flatnonzero(np.diff(crashes))]
    return Trial(film["seed"], seconds, scores, film["ticks"] // 2 * dt, film["ticks"] * dt,
                 np.array([x["tick"] * dt for x in hits]), np.array([nearest(x, room) for x in hits]))


def quiet(trial, late):
    """Airborne samples with a fully observed, crash-free second ahead."""
    t = trial.seconds
    limit = trial.end if late else trial.midpoint
    indices = np.searchsorted(trial.impacts, t, side="right")
    next_impact = np.append(trial.impacts, np.inf)[indices]
    return ((t > trial.midpoint) == late) & (t <= limit - 1 + 1e-8) & (next_impact > t + 1 + 1e-8)


def thresholds(trials, budget):
    """Fit thresholds on early negative examples only, pooled across seeds."""
    if not 0 < budget < 1:
        raise ValueError("Use a fraction strictly between zero and one.")
    values = np.concatenate([t.scores["Nearest"][quiet(t, False)] for t in trials])
    limits = {}
    for key in trials[0].scores:
        train = (values if key == "Nearest 15 s earlier" else
                 np.concatenate([t.scores[key][quiet(t, False)] for t in trials]))
        limits[key] = float(np.quantile(train, 1 - budget, method="higher"))
    return limits


def count(trial, key, limit):
    """At most one warning per crash. Report alarm burden on clean samples separately."""
    alarms = (trial.scores[key] > limit) & (trial.seconds > trial.midpoint)
    times = trial.seconds[alarms]
    clean = quiet(trial, True)
    row = dict(clean=int(clean.sum()), false=int((alarms & clean).sum()), hits=0, warned=0,
               obstacles=0, warned_obstacles=0, last_moment=0)
    for impact, surface in zip(trial.impacts, trial.objects, strict=True):
        if impact <= trial.midpoint:
            continue
        lead = impact - times
        ahead = np.any((lead >= .2 - 1e-8) & (lead <= 1 + 1e-8))
        row["hits"] += 1
        row["warned"] += int(ahead)
        if not ahead:
            row["last_moment"] += int(np.any((lead > 0) & (lead < .2)))
        if surface == "obstacle":
            row["obstacles"] += 1
            row["warned_obstacles"] += int(ahead)
    return row


def load_trials(name, life):
    data = json.loads((ROOT / "results" / f"{name}.json").read_text())
    row = data["lives"][life]
    trials = []
    for key, seed, counters in zip(row["replay_per_seed"], data["seeds"], row["flight_per_seed"], strict=True):
        film = load_recording(key)
        if (film["seed"], film["life"], film["brain"], film["summary"]) != (seed, life, data["brain"], counters):
            raise ValueError("Flight and measurement disagree")
        trials.append(signals(film))
    return trials


def report(name, life, test_name=None):
    train = load_trials(name, life)
    test = train if not test_name or name == test_name else load_trials(test_name, life)
    print(f"\n### `{life}` · calibrate on `{name}`, evaluate on `{test_name or name}`\n")
    print("| Budget | Signal | Cutoff | Warned by seed | Warned | Obstacles | Only <0.2 s | False alarm time |")
    print("|---|---|---|---|---|---|---|---|")
    for budget in (.01, .05):
        for key, limit in thresholds(train, budget).items():
            rows = [count(t, key, limit) for t in test]
            totals = {k: sum(r[k] for r in rows) for k in rows[0]}
            by_seed = ", ".join(f"{r['warned']}/{r['hits']}" for r in rows)
            rate = totals["false"] / totals["clean"]
            print(f"| {budget:.0%} | {key} | {limit:.4f} | {by_seed} | {totals['warned']}/{totals['hits']} "
                  f"| {totals['warned_obstacles']}/{totals['obstacles']} | {totals['last_moment']} | {rate:.2%} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--life", choices=["course", "pilot"], default="course")
    parser.add_argument("--test", help="apply the early thresholds to a different recording's second half")
    args = parser.parse_args()
    report(args.name, args.life, args.test)
