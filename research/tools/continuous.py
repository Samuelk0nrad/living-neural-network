"""Use the viewer's live controller across a fixed sequence of device changes.

    PYTHONPATH=. uv run python research/tools/continuous.py stack

This is a wiring and numerical stability check. It is deliberately separate
from the scored lives, which have different durations and reference policies.
"""

import argparse
import json

import numpy as np

from lab.watch.session import Session
from lab.worlds import DT


TRACKER = "tracker:y_motor=False"
COURSE = "quad:course='mixed'"

# Body, changes at entry, duration in units. One unit defaults to five seconds.
PLAN = (
    (TRACKER, (), 2),
    (TRACKER, ("plug:y_motor", "plug:sonar"), 1),
    (TRACKER, ("unplug:camera", "plug:ears"), 2),
    (TRACKER, ("fail:ears", "plug:retina"), 1),
    (TRACKER, ("heal:ears", "flip:thrust_x"), 1),
    (TRACKER, ("flip:thrust_x", "unplug:ears", "unplug:retina", "plug:camera"), 1),
    ("arm", (), 2),
    ("arm", ("swap:muscles",), 1),
    ("arm", ("swap:muscles",), 1),
    (COURSE, (), 3),
    (COURSE, ("gust", "weak_rotor"), 1),
    (COURSE, ("weak_rotor",), 1),
    ("rough:body='drone'", (), 2),
    ("scene", (), 13),
    ("scene", ("fail:picture",), 1),
    ("scene", ("heal:picture",), 1),
    (COURSE, (), 2),
    ("arm", (), 2),
    (TRACKER, ("unplug:sonar", "unplug:y_motor"), 2),
)


def check_signals(session):
    if session.error:
        raise RuntimeError(session.error)
    if session.body.wiring.faults or not np.isfinite(session.valence):
        raise ValueError(f"Bad command or feeling on tick {session.ticks}")
    expected = {key for key, port in session.attached.items() if port.kind == "actuator"}
    if expected != set(session.commands):
        raise ValueError(f"Unexpected motor ports on tick {session.ticks}")
    for kind, values in (("actuator", session.commands), ("sensor", session.brain.prediction or {})):
        for key, value in values.items():
            port = session.attached.get(key)
            if port is None or port.kind != kind or np.shape(value) != (port.size,):
                raise ValueError(f"Wrong {kind} port or size for {key} on tick {session.ticks}")
            if not np.all(np.isfinite(value)) or (kind == "actuator" and np.any(np.abs(value) > 1)):
                raise ValueError(f"Invalid {kind} value on {key} on tick {session.ticks}")


def run(spec="stack", seed=0, ticks=250):
    if ticks <= 0:
        raise ValueError("Each step in the plan needs at least one tick.")
    session = Session(spec, TRACKER, seed)
    original, ports = session.brain, dict(session.attached)
    visited = {TRACKER: session.body}
    steps = []
    for key, events, units in PLAN:
        if key != session.body.key:
            session.enter(key)
        if visited.setdefault(key, session.body) is not session.body:
            raise RuntimeError(f"Lost the body state of {key}")
        for event in events:
            if event not in {item["name"] for item in session.actions_menu()}:
                raise ValueError(f"Unavailable event {event} in {key}")
            session.event(event)
        for _ in range(units * ticks):
            session.tick()
            check_signals(session)
        if session.brain is not original:
            raise RuntimeError(f"The brain was replaced in {key}")
        steps.append(dict(body=key, events=events, tick=session.ticks, ports=len(session.attached)))
        print(f"{session.ticks:6}  {key}  {' '.join(events)}", flush=True)
    if session.attached != ports or session.body.key != TRACKER:
        raise RuntimeError("The initial wiring was not restored.")
    return dict(brain=spec, seed=seed, unit_ticks=ticks, bodies=len(visited), ticks=session.ticks,
                seconds=session.ticks * DT, events=sum(len(s["events"]) for s in steps),
                faults=sum(body.wiring.faults for body in visited.values()), steps=steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brain", nargs="?", default="stack")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ticks", type=int, default=250, help="length of one unit of the plan")
    parser.add_argument("--save", help="optional JSON file for the completed diagnostic")
    args = parser.parse_args()
    result = run(args.brain, args.seed, args.ticks)
    if args.save:
        with open(args.save, "w") as out:
            print(json.dumps(result, indent=2, allow_nan=False), file=out)
    print({k: v for k, v in result.items() if k != "steps"})
