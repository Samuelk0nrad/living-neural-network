"""Intervene on a copy once, then let each flight follow its own route.

    PYTHONPATH=. uv run python research/tools/flight_follow.py --run 0 1 2 3 4 5
    PYTHONPATH=. uv run python research/tools/flight_follow.py --run 12 13 14 15 16 17

This diagnostic knows which readings are range measurements. Only the
measuring script can see the room, impacts and the natural future.
"""

import argparse
from collections import deque
from copy import deepcopy
import json

import numpy as np

from lab.brains import load
from lab.flight import Flight
from lab.life import Wiring, live
from lab.suite import DT, LIVES
from research.tools.flight_actions import BASE, PUSH, SAVE, SIGNAL, STEPS, course, menu, state
from research.tools.flight_warnings import load_trials, thresholds


SPEC = "reflex2:inner='tumble'"
CHOICES = ("continue", "opposite", "release", "random")


def cue(peaks, elapsed, senses, valence, threshold):
    """Match the 10 Hz extrapolation, using the current and two earlier readings."""
    if elapsed % 5:
        return False
    if valence < -.9:
        peaks.clear()
        return False
    peaks.append(max(senses["lidar"].max(), senses["updown"].max()))
    return len(peaks) == 3 and peaks[-1] + .5 / (10 * DT) * max(0., peaks[-1] - peaks[0]) > threshold


def follow(origin, seed, choice, limit, reference):
    brain, body, senses, valence, flight, peaks, history = deepcopy(origin)
    wiring = Wiring(seed, "#0")
    for port in body.ports():
        wiring.plug(port)
    motors = [p for p in body.ports() if p.kind == "actuator"]
    mid = flight.ticks // 2
    fired = used = touched = 0
    used_here = False
    start = mid - STEPS
    requests = None
    hold = brain._hold

    def intervene(z, wanted, down):
        nonlocal used, touched, used_here
        if requests is not None and not down and i - start < PUSH:
            if not used_here:
                touched += 1
                used_here = True
            used += 1
            wanted = requests[i - start]
        return hold(z, wanted, down)

    brain._hold = intervene
    total = 0.
    for i in range(mid, flight.ticks):
        # The sample at the midpoint was already added by the original flight.
        if i > mid:
            alert = cue(peaks, i, senses, valence, limit)
            if alert and i - start >= STEPS and i + STEPS <= flight.ticks:
                fired += 1
                used_here = False
                start = i
                requests = menu(history, seed, i)[choice]
        if valence < -.9:
            requests = None
        actions = brain.step(wiring.to_brain(senses), valence, DT)
        history.append(brain._vector(brain.inner.command))
        applied = wiring.to_body(actions, motors)
        valence = body.step(applied)
        total += valence
        senses = body.sense()
        flight(i, body, senses, applied, valence)
        if choice == "continue" and not np.array_equal(reference[i - mid], state(body, valence)):
            raise ValueError(f"Unchanged flight diverged at {i + 1}")
    del brain._hold
    if wiring.faults or not np.isfinite(total):
        raise ValueError("Fault in a copied trajectory")
    return dict(alerts=fired, reached_loop=touched, modified_ticks=used,
                mean_valence=total / (flight.ticks - mid), flight=flight.result())


def run(seed, limit, *, scale=1.):
    life = LIVES["course"].scaled(scale)
    length = round(sum(p.minutes for p in life.phases) * 60 / DT)
    mid = length // 2
    original = load(SPEC)(seed)
    observer = Flight(length)
    history, peaks = deque(maxlen=PUSH), deque(maxlen=3)
    reference = []
    origin = None

    def measure(tick, world, senses, actions, valence):
        nonlocal origin
        observer(tick, world, senses, actions, valence)
        if tick < mid:
            history.append(original._vector(original.inner.command))
            cue(peaks, tick + 1, senses, valence, limit)
            if tick + 1 == mid:
                origin = deepcopy((original, world, senses, valence, observer, peaks, history))
        else:
            reference.append(state(world, valence))

    record = live(life, seed, original, watch=measure)
    if record.error or record.faults or origin is None or len(reference) != length - mid:
        raise ValueError(record.error or "Incomplete natural flight")
    if seed in range(6) and scale == 1.:
        _, movie = course(seed)
        if observer.result() != movie["summary"]:
            raise ValueError("The original recording did not reproduce")
    rows = {choice: follow(origin, seed, choice, limit, reference) for choice in CHOICES}
    if rows["continue"]["flight"] != observer.result():
        raise ValueError("Flight metrics changed when making a copy")
    return dict(brain=SPEC, seed=seed, scale=scale, threshold=limit, checked_ticks=len(reference),
                spacing=STEPS, duration=PUSH, choices=rows)


def show(runs):
    print("| Request | Crashes | Targets | Average valence | Alerts | Reached loop | Crashes by seed |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for key in CHOICES:
        results = [r["choices"][key] for r in runs]
        crashes = [r["flight"]["last_half_crashes"] for r in results]
        hits = sum(r["flight"]["last_half_targets"] for r in results)
        mean = np.mean([r["mean_valence"] for r in results])
        alerts = sum(r["alerts"] for r in results)
        touched = sum(r["reached_loop"] for r in results)
        print(f"| {key} | {sum(crashes)} | {hits} | {mean:+.5f} | {alerts} | {touched} | "
              f"{', '.join(map(str, crashes))} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", nargs="+", type=int)
    mode.add_argument("--show", nargs="+", type=int)
    args = parser.parse_args()
    limit = thresholds(load_trials(BASE, "course"), .05)[SIGNAL]
    results = []
    for seed in args.run or args.show:
        path = SAVE / f"flight-follow-{seed}.json"
        if args.run:
            result = run(seed, limit)
            draft = path.with_suffix(".part")
            draft.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
            draft.replace(path)
            print(f"seed {seed} completed", flush=True)
        else:
            result = json.loads(path.read_text())
        if (result["seed"] != seed or result["scale"] != 1. or result["threshold"] != limit
                or result["brain"] != SPEC or result["spacing"] != STEPS or result["duration"] != PUSH
                or tuple(result["choices"]) != CHOICES or result["checked_ticks"] != 30000):
            raise ValueError("Different intervention or incomplete experiment")
        results.append(result)
    show(results)


if __name__ == "__main__":
    main()
