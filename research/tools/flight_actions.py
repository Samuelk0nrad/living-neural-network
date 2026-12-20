"""What can a change of request do after a warning? Only test copies of S1's reflex.

    PYTHONPATH=. uv run python research/tools/flight_actions.py --run 0 1 2
    PYTHONPATH=. uv run python research/tools/flight_actions.py --show 0 1 2

The original flight always continues without intervention. This experiment
asks whether a short action could change its fate from each sampled state.
The best copied future is an upper bound on this menu, never a policy.
"""

import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from lab.brains import load
from lab.life import Wiring, live
from lab.suite import DT, LIVES
from research.tools.flight_paths import ROOT, load_recording
from research.tools.flight_warnings import load_trials, signals, thresholds


BASE = "reflex2-tumble"
SIGNAL = "Peak with change"
PUSH = round(.5 / DT)
STEPS = round(4 / DT)
SAVE = Path(__file__).parent / "data"


def moments(trial, limit):
    """First eligible alert, then one per four seconds, without looking at outcomes."""
    starts = []
    for t, value in zip(trial.seconds, trial.scores[SIGNAL], strict=True):
        tick = round(t / DT)
        if t <= trial.midpoint or tick + STEPS > round(trial.end / DT) or value <= limit:
            continue
        if not starts or tick - starts[-1] >= STEPS:
            starts.append(tick)
    return starts


def menu(history, seed, tick):
    """Commands for the request interface. No pose, distance or surface enters here."""
    rng = np.random.default_rng([seed, tick, 692])
    trace = np.array(history)
    last = trace[-1]
    random = rng.permutation(last) * rng.choice([-1., 1.], size=len(last))
    def repeat(x):
        return np.tile(x, (PUSH, 1))

    choices = {"continue": None, "release": np.zeros_like(trace), "opposite": repeat(-last),
               "random": repeat(random), "reverse_order": -trace[::-1],
               "shuffled_order": -rng.permutation(trace, axis=0)}
    for i, unit in enumerate(np.eye(len(last))):
        choices[f"axis_{i}+"] = repeat(unit)
        choices[f"axis_{i}-"] = repeat(-unit)
    return choices


def state(body, valence):
    return np.concatenate([body.pos, body.vel, body.rot.ravel(), body.omega, body.thrust, body.target,
                           [body.down, body.crashes, body.reached, valence]])


def future(brain, world, seed, senses, valence, commands, *, track_ticks=0):
    """Take a fresh copy of the complete state, including both random streams."""
    model, body = deepcopy((brain, world))
    wiring = Wiring(seed, "#0")
    for port in body.ports():
        wiring.plug(port)
    motors = [p for p in body.ports() if p.kind == "actuator"]
    start = body.crashes
    used = 0
    trace = []
    if commands is not None:
        hold = model._hold

        def intervene(z, wanted, down):
            nonlocal used
            if i < len(commands) and not down and body.crashes == start:
                used += 1
                wanted = commands[i]
            return hold(z, wanted, down)

        model._hold = intervene  # only this disposable copy, only while the reflex is engaged

    first = None
    total = 0.0
    for i in range(STEPS):
        proposal = model.step(wiring.to_brain(senses), valence, DT)
        valence = body.step(wiring.to_body(proposal, motors))
        senses = body.sense()
        if body.crashes > start and first is None:
            first = i + 1
        if commands is None:
            trace.append(state(body, valence))
        elif i < track_ticks and (first is None or first == i + 1):
            trace.append(body.pos.copy())
        total += valence
    if wiring.faults or not np.isfinite(total):
        raise ValueError("Invalid trial in copied body")
    if commands is not None:
        del model._hold  # release the temporary method's reference to this copy
    row = dict(first=first, crashes=body.crashes - start, reached=body.reached - world.reached,
               mean_valence=total / STEPS, modified_ticks=used)
    return row, trace


def course(seed):
    name = BASE if seed <= 2 else BASE + "-fresh"
    data = json.loads((ROOT / "results" / f"{name}.json").read_text())
    ident = data["lives"]["course"]["replay_per_seed"][data["seeds"].index(seed)]
    movie = load_recording(ident)
    if (movie["seed"], movie["life"], movie["brain"], movie["dt"]) != (seed, "course", "reflex2:inner='tumble'", DT):
        raise ValueError("This diagnostic needs the original clean mixed-room tumble flights.")
    return ident, movie


def probes(movie, starts, *, track_until_impact=False):
    """Run disposable futures at specified ticks, including overlapping intervals."""
    seed = movie["seed"]
    frames = {f["tick"]: f for f in movie["frames"]}
    brain = load(movie["brain"])(seed)
    history = deque(maxlen=PUSH)
    expected = {}
    rows = []

    def observe(tick, world, senses, actions, valence):
        elapsed = tick + 1
        if elapsed in expected:
            actual = state(world, valence)
            for prediction in expected.pop(elapsed):
                if not np.array_equal(prediction, actual):
                    raise ValueError(f"Unchanged copy diverged at tick {elapsed}")
        if elapsed in frames:
            view = world.view()
            if any(view[k] != frames[elapsed][k] for k in ("pos", "rot", "target", "rays", "crashes", "reached")):
                raise ValueError(f"Replay diverged at tick {elapsed}")
        history.append(brain._vector(brain.inner.command))
        if elapsed not in starts:
            return
        if len(history) != PUSH:
            raise ValueError("Incomplete request history")
        outcomes = {}
        positions = None
        for label, sequence in menu(history, seed, elapsed).items():
            row, trace = future(brain, world, seed, senses, valence, sequence,
                                track_ticks=0 if positions is None else len(positions))
            outcomes[label] = row
            if label == "continue":
                for when, prediction in enumerate(trace, elapsed + 1):
                    expected.setdefault(when, []).append(prediction)
                if track_until_impact:
                    if row["first"] is None:
                        raise ValueError("The timed probe must include a collision")
                    positions = np.asarray(trace)[:row["first"], :3]
            elif track_until_impact:
                # Compare only until the first contact in either trajectory.
                delta = np.asarray(trace) - positions[:len(trace)]
                row["max_distance"] = float(np.linalg.norm(delta, axis=1).max())
        rows.append(dict(tick=elapsed, engaged=bool(brain.engaged), outcomes=outcomes))
        if len(rows) % 10 == 0:
            print(f"seed {seed} · {len(rows)} of {len(starts)} probes", flush=True)

    record = live(LIVES["course"], seed, brain, watch=observe)
    if record.error or record.faults or expected or len(rows) != len(starts):
        raise ValueError(record.error or "Incomplete or faulty reproduction")
    return rows


def run(seed, limit):
    ident, movie = course(seed)
    rows = probes(movie, moments(signals(movie), limit))
    return dict(seed=seed, replay=ident, threshold=limit, dt=DT, push_ticks=PUSH,
                window_ticks=STEPS, checked_ticks=len(rows) * STEPS, windows=rows)


def summarize(rows, label, seconds):
    """Count windows with at least one collision, and give both directions of change."""
    def impact(outcome):
        return outcome["first"] is not None and outcome["first"] <= round(seconds / DT)
    prevented = caused = both = 0
    differences = []
    for row in rows:
        choices = row["outcomes"]
        before = choices["continue"]
        if label == "any_clear":
            # Optimistic bound. Always keep the incumbent as one of the options.
            after = min(choices.values(), key=lambda x: (impact(x), -x["mean_valence"]))
        else:
            after = choices[label]
        a, b = impact(before), impact(after)
        prevented += a and not b
        caused += b and not a
        both += a and b
        differences.append(after["mean_valence"] - before["mean_valence"])
    return dict(would_crash=both + prevented, still_crash=both + caused, prevented=prevented,
                caused=caused, change=float(np.mean(differences)))


def show(runs):
    windows = [window for run in runs for window in run["windows"]]
    print(f"{len(windows)} alerts, {sum(w['engaged'] for w in windows)} with balance engaged")
    print("| Request | Crashes by 1 s | Crashes by 4 s | Avoided by 4 s | Added by 4 s | Change in mean valence |")
    print("|---|---:|---:|---:|---:|---:|")
    for label in ("continue", "release", "opposite", "random", "reverse_order", "shuffled_order", "any_clear"):
        first = summarize(windows, label, 1)
        last = summarize(windows, label, 4)
        print(f"| {label} | {first['still_crash']} | {last['still_crash']} | {last['prevented']} "
              f"| {last['caused']} | {last['change']:+.5f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=int, nargs="+")
    mode.add_argument("--show", type=int, nargs="+")
    args = parser.parse_args()
    results = []
    limit = thresholds(load_trials(BASE, "course"), .05)[SIGNAL]
    for seed in args.run or args.show:
        file = SAVE / f"flight-actions-{seed}.json"
        if args.run:
            result = run(seed, limit)
            draft = file.with_suffix(".part")
            draft.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
            draft.replace(file)
        else:
            result = json.loads(file.read_text())
        if result["threshold"] != limit or result["seed"] != seed:
            raise ValueError("Wrong threshold or seed in the stored intervention study")
        results.append(result)
    show(results)


if __name__ == "__main__":
    main()
