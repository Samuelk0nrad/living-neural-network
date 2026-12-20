"""Vary the relaunch position and the decision to retry the motors in copies.

    PYTHONPATH=. uv run python research/tools/flight_launch.py --run 0 1 2
    PYTHONPATH=. uv run python research/tools/flight_launch.py --show 0 1 2
    PYTHONPATH=. uv run python research/tools/flight_launch.py --last-loop --run 0 1 2

These are paired diagnostics on the original course, never a policy.
The controller being scored has no access to the launch event or position.
"""

import argparse
from copy import deepcopy
import json

import numpy as np

from lab.brains import load
from lab.life import Wiring, live
from lab.suite import DT, LIVES
from lab.worlds.quad import LAUNCH
from research.tools.flight_actions import SAVE, course, state
from research.tools.flight_recovery import recoveries


STEPS = round(3 / DT)
CHOICES = ("unchanged", "initial_spot", "no_new_test", "both")
MOTORS = ("unchanged", "weak", "reversed")
BACKUPS = tuple(key + suffix for key in MOTORS for suffix in ("", "_restore"))


def offer_loop(model, previous):
    if previous is None or model.model is not None:
        raise ValueError("Restore only when an earlier loop is available and the current one is absent")
    # Keep current data, suspicion, tests, random states and the ordinary
    # checks before taking control. Only supply the last accepted parameters.
    model.model, model.gain, model.family = deepcopy(previous)
    model.needed = model.ready = True


def outcome(brain, world, seed, valence, choice, steps, previous=None):
    model, body = deepcopy((brain, world))
    if choice not in CHOICES + BACKUPS:
        raise ValueError(f"Unknown control {choice}")
    if choice in ("initial_spot", "both"):
        # A normal launch already levelled the drone. Change position only.
        body.pos = LAUNCH.copy()
    if choice in ("no_new_test", "both"):
        model.question = 0
    wiring = Wiring(seed, "#0")
    for port in body.ports():
        wiring.plug(port)
    motors = [p for p in body.ports() if p.kind == "actuator"]
    if choice.startswith("weak"):
        body.event("weak_rotor")
    elif choice.startswith("reversed"):
        if not wiring.event("flip:rotors"):
            raise ValueError("The chosen motor is missing")
    if choice.endswith("_restore"):
        offer_loop(model, previous)
    first = held = None
    trace = []
    for tick in range(1, steps + 1):
        requests = model.step(wiring.to_brain(body.sense()), valence, DT)
        if held is None and model.engaged:
            held = tick
        valence = body.step(wiring.to_body(requests, motors))
        if choice == "unchanged":
            trace.append(state(body, valence))
        if body.crashes > world.crashes and first is None:
            first = tick
            result = snapshot(model, brain, held, first)
    if wiring.faults or not np.isfinite(valence):
        raise ValueError("Invalid trial in copied body")
    if first is None:
        if steps < STEPS:
            raise ValueError("A censored case cannot be compared at three seconds")
        result = snapshot(model, brain, held, None)
    return result, trace


def snapshot(model, original, first_hold, first_crash):
    """Events up to and including the first contact, never a second launch."""
    return dict(first_crash=first_crash, first_hold=first_hold,
                tested=int(model.trials - original.trials),
                rescued=int(model.falls - original.falls),
                let_go=int(model.letgo - original.letgo),
                questioned=bool(model.questioned_at != original.questioned_at))


def failed(row):
    tick = row["first_crash"]
    return tick is not None and tick < STEPS


def run(seed, last_loop=False):
    ident, film = course(seed)
    totals = recoveries(film)
    if last_loop:
        original = json.loads((SAVE / f"flight-launch-{seed}.json").read_text())
        if original["recording"] != ident or original["steps"] != STEPS or original["dt"] != DT:
            raise ValueError("Different source for the repeat")
        missing = {r["tick"]: r["outcomes"]["unchanged"] for r in original["launches"] if not r["has_model"]}
    frames = {f["tick"]: f for f in film["frames"]}
    brain = load(film["brain"])(seed)
    expected = {}
    rows = []
    down = False
    checked = 0
    previous = parameters = None
    held_at = None

    def observe(tick, world, senses, actions, valence):
        nonlocal down, checked, held_at, previous, parameters
        now = tick + 1
        if now in expected:
            actual = state(world, valence)
            for prediction in expected.pop(now):
                if not np.array_equal(prediction, actual):
                    raise ValueError(f"Unchanged copy diverged at tick {now}")
                checked += 1
        if now in frames:
            view = world.view()
            keys = ("pos", "rot", "target", "rays", "crashes", "reached", "down")
            if any(view[k] != frames[now][k] for k in keys):
                raise ValueError(f"Replay diverged at tick {now}")
        launched = down and not world.down
        down = bool(world.down)
        if last_loop and not down and not launched and brain.engaged:
            current = (brain.model, brain.gain, brain.family)
            if parameters is None or any(a is not b for a, b in zip(current, parameters)):
                previous = deepcopy(current)
                parameters = current
            held_at = now
        if not launched or now <= film["ticks"] // 2:
            return
        if last_loop and brain.model is not None:
            return
        steps = min(STEPS, film["ticks"] - now)
        trials = {}
        for choice in BACKUPS if last_loop else CHOICES:
            trials[choice], trace = outcome(brain, world, seed, valence, choice, steps, previous)
            for when, prediction in enumerate(trace, now + 1):
                expected.setdefault(when, []).append(prediction)
        rows.append(dict(tick=now, pos=world.pos.tolist(), ready=bool(brain.ready),
                         engaged=bool(brain.engaged), tests_left=int(brain.testing),
                         has_model=brain.model is not None, outcomes=trials))
        if last_loop:
            if missing.pop(now, None) != trials["unchanged"]:
                raise ValueError(f"Control outcome differs at {now}")
            rows[-1].update(held_at=held_at, pending_judgement=brain.suspect is not None)

    result = live(LIVES["course"], seed, brain, watch=observe)
    if result.error or result.faults or expected or (missing if last_loop else len(rows) != totals["relaunches"]):
        raise ValueError(result.error or "Incomplete or faulty reproduction")
    if not last_loop and sum(failed(row["outcomes"]["unchanged"]) for row in rows) != totals["failed"]:
        raise ValueError("Relaunch outcomes disagree with the recording")
    data = dict(seed=seed, recording=ident, dt=DT, steps=STEPS, checked_ticks=checked, launches=rows)
    path = SAVE / f"flight-{'loop' if last_loop else 'launch'}-{seed}.json"
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Seed {seed} · {len(rows)} launches · {checked} identical steps", flush=True)


def show(seeds, last_loop=False):
    prefix = "loop" if last_loop else "launch"
    runs = [json.loads((SAVE / f"flight-{prefix}-{s}.json").read_text()) for s in seeds]
    rows = [r for result in runs for r in result["launches"]]
    print(f"{len(rows)} relaunches, {sum(d['checked_ticks'] for d in runs)} matched ticks")
    if last_loop:
        print(f"{sum(r['pending_judgement'] for r in rows)} awaiting a judgement about the old model")
        first = []
        for run in runs:
            seen = set()
            for row in run["launches"]:
                if row["held_at"] not in seen:
                    first.append(row["outcomes"])
                    seen.add(row["held_at"])
        print(f"First observed launch after each of {len(first)} losses on unchanged motors,"
              f" {sum(failed(v['unchanged']) for v in first)} failed before,"
              f" {sum(failed(v['unchanged_restore']) for v in first)} after")
        print("| Motors | Failed | With previous loop | Prevented | Caused | Engaged | Dropped again |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for key in MOTORS:
            base = [failed(row["outcomes"][key]) for row in rows]
            restored = [row["outcomes"][key + "_restore"] for row in rows]
            after = [failed(r) for r in restored]
            saved = sum(a and not b for a, b in zip(base, after))
            lost = sum(b and not a for a, b in zip(base, after))
            print(f"| {key} | {sum(base)} | {sum(after)} | {saved} | {lost} |"
                  f" {sum(r['first_hold'] is not None for r in restored)} |"
                  f" {sum(bool(r['let_go']) for r in restored)} |")
        return
    print("| Choice | Failed | Prevented | Caused | Early failures by seed |")
    print("|---|---:|---:|---:|---|")
    original = [failed(row["outcomes"]["unchanged"]) for row in rows]
    for choice in CHOICES:
        after = [failed(row["outcomes"][choice]) for row in rows]
        saved = sum(a and not b for a, b in zip(original, after))
        caused = sum(b and not a for a, b in zip(original, after))
        counts = [sum(failed(r["outcomes"][choice]) for r in run["launches"]) for run in runs]
        print(f"| {choice} | {sum(after)} | {saved} | {caused} | {', '.join(map(str, counts))} |")
    for group in (True, False):
        subset = [r for r, f in zip(rows, original) if f == group]
        raw = [r["outcomes"]["unchanged"] for r in subset]
        print("Failed" if group else "Survived", len(raw),
              {k: sum(bool(r[k]) for r in subset) for k in ("ready", "engaged", "has_model", "tests_left")},
              {k: sum(bool(r[k]) for r in raw) for k in ("rescued", "tested", "questioned", "let_go", "first_hold")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--last-loop", action="store_true", help="Repeat the relaunches without a motor model")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=int, nargs="+")
    group.add_argument("--show", type=int, nargs="+")
    options = parser.parse_args()
    if options.run:
        for value in options.run:
            run(value, options.last_loop)
    show(options.run or options.show, options.last_loop)
