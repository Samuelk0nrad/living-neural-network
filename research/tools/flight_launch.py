"""Vary the relaunch position and the decision to retry the motors in copies.

    PYTHONPATH=. uv run python research/tools/flight_launch.py --run 0 1 2
    PYTHONPATH=. uv run python research/tools/flight_launch.py --show 0 1 2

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


def outcome(brain, world, seed, valence, choice, steps):
    model, body = deepcopy((brain, world))
    if choice in ("initial_spot", "both"):
        # A normal launch already levelled the drone. Change position only.
        body.pos = LAUNCH.copy()
    if choice in ("no_new_test", "both"):
        model.question = 0
    wiring = Wiring(seed, "#0")
    for port in body.ports():
        wiring.plug(port)
    motors = [p for p in body.ports() if p.kind == "actuator"]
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


def run(seed):
    ident, film = course(seed)
    totals = recoveries(film)
    frames = {f["tick"]: f for f in film["frames"]}
    brain = load(film["brain"])(seed)
    expected = {}
    rows = []
    down = False
    checked = 0

    def observe(tick, world, senses, actions, valence):
        nonlocal down, checked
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
        if not launched or now <= film["ticks"] // 2:
            return
        steps = min(STEPS, film["ticks"] - now)
        trials = {}
        for choice in CHOICES:
            trials[choice], trace = outcome(brain, world, seed, valence, choice, steps)
            for when, prediction in enumerate(trace, now + 1):
                expected.setdefault(when, []).append(prediction)
        rows.append(dict(tick=now, pos=world.pos.tolist(), ready=bool(brain.ready),
                         engaged=bool(brain.engaged), tests_left=int(brain.testing),
                         has_model=brain.model is not None, outcomes=trials))

    result = live(LIVES["course"], seed, brain, watch=observe)
    if result.error or result.faults or expected or len(rows) != totals["relaunches"]:
        raise ValueError(result.error or "Incomplete or faulty reproduction")
    if sum(failed(row["outcomes"]["unchanged"]) for row in rows) != totals["failed"]:
        raise ValueError("Relaunch outcomes disagree with the recording")
    data = dict(seed=seed, recording=ident, dt=DT, steps=STEPS, checked_ticks=checked, launches=rows)
    path = SAVE / f"flight-launch-{seed}.json"
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n")
    print(f"Seed {seed} · {len(rows)} launches · {checked} identical steps", flush=True)


def show(seeds):
    runs = [json.loads((SAVE / f"flight-launch-{s}.json").read_text()) for s in seeds]
    rows = [r for result in runs for r in result["launches"]]
    print(f"{len(rows)} relaunches, {sum(d['checked_ticks'] for d in runs)} matched ticks")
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
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=int, nargs="+")
    group.add_argument("--show", type=int, nargs="+")
    options = parser.parse_args()
    if options.run:
        for value in options.run:
            run(value)
    show(options.run or options.show)
