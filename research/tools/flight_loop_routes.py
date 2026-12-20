"""Follow the effects of offering a discarded loop on every subsequent launch.

    PYTHONPATH=. uv run python research/tools/flight_loop_routes.py --run 0 1 2
    PYTHONPATH=. uv run python research/tools/flight_loop_routes.py --show 0 1 2

The measuring script sees exact launch times. No model or benchmark does.
"""

import argparse
from copy import deepcopy
from dataclasses import dataclass
import json

import numpy as np

from lab.brains import load
from lab.flight import Flight
from lab.life import Wiring, live
from lab.suite import DT, LIVES
from research.tools.flight_actions import SAVE, course, state
from research.tools.flight_follow import SPEC
from research.tools.flight_launch import MOTORS, STEPS, offer_loop


RULES = ("natural", "every", "once")


@dataclass
class History:
    down: bool = False
    launch: int = 0
    last: tuple | None = None
    accepted: int | None = None
    offered: int | None = None
    offers: int = 0
    early: int = 0

    def observe(self, brain, down, tick, rule="natural"):
        """Called after the body moves. A new offer first affects the next decision."""
        launched = self.down and not down
        if down and not self.down and tick - self.launch < STEPS:
            self.early += 1
        self.down = down
        if launched:
            self.launch = tick
            permitted = rule == "every" or (rule == "once" and self.accepted != self.offered)
            if permitted and brain.model is None and self.last is not None:
                offer_loop(brain, self.last)
                self.offered = self.accepted
                self.offers += 1
        elif not down and brain.engaged:
            # The learner replaces these parameter dictionaries when it fits
            # a new model. Its counter is unchanged by our observer's offer.
            self.last = (brain.model, brain.gain, brain.family)
            self.accepted = int(brain.log["adopted"])


def follow(origin, seed, motor, rule, reference):
    brain, body, valence, flight, history = deepcopy(origin)
    history.early = 0
    mid = flight.ticks // 2
    wiring = Wiring(seed, "#0")
    for port in body.ports():
        wiring.plug(port)
    motors = [p for p in body.ports() if p.kind == "actuator"]
    if motor == "weak":
        body.event("weak_rotor")
    if motor == "reversed" and not wiring.event("flip:rotors"):
        raise ValueError("Missing motor port")
    total = 0.
    senses = body.sense()
    for i in range(mid, flight.ticks):
        requests = brain.step(wiring.to_brain(senses), valence, DT)
        applied = wiring.to_body(requests, motors)
        valence = body.step(applied)
        total += valence
        senses = body.sense()
        flight(i, body, senses, applied, valence)
        history.observe(brain, bool(body.down), i + 1, rule)
        if rule == "natural" and motor == "unchanged" and not np.array_equal(reference[i-mid], state(body, valence)):
            raise ValueError(f"Unchanged flight diverged at {i + 1}")
    if wiring.faults or not np.isfinite(total):
        raise ValueError("Fault in a copied trajectory")
    return dict(offers=history.offers, early=history.early, mean_valence=total / (flight.ticks - mid),
                flight=flight.result())


def run(seed, scale=1.):
    life = LIVES["course"].scaled(scale)
    ticks = round(sum(p.minutes for p in life.phases) * 60 / DT)
    brain, observer, history = load(SPEC)(seed), Flight(ticks), History()
    origin = None
    reference = []

    def watch(tick, world, senses, actions, valence):
        nonlocal origin
        observer(tick, world, senses, actions, valence)
        if tick < ticks // 2:
            history.observe(brain, bool(world.down), tick + 1)
            if tick + 1 == ticks // 2:
                origin = deepcopy((brain, world, valence, observer, history))
        else:
            reference.append(state(world, valence))

    record = live(life, seed, brain, watch=watch)
    if record.error or record.faults or origin is None or len(reference) != ticks - ticks // 2:
        raise ValueError(record.error or "Incomplete natural flight")
    if scale == 1 and seed in range(6):
        _, film = course(seed)
        if observer.result() != film["summary"]:
            raise ValueError("The original recording did not reproduce")
    results = {}
    for motor in MOTORS:
        results[motor] = {rule: follow(origin, seed, motor, rule, reference) for rule in RULES}
        if scale == 1:
            print(f"Seed {seed} · {motor} finished", flush=True)
    if results["unchanged"]["natural"]["flight"] != observer.result():
        raise ValueError("Flight metrics changed when making a copy")
    return dict(brain=SPEC, seed=seed, scale=scale, checked_ticks=len(reference), conditions=results)


def show(runs):
    print(f"{sum(r['checked_ticks'] for r in runs)} unchanged ticks checked")
    print("| Motors | Rule | Crashes | Early | Targets | Airborne | Feeling | Offers | Crashes by seed |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for motor in MOTORS:
        for rule in RULES:
            rows = [r["conditions"][motor][rule] for r in runs]
            crashes = [r["flight"]["last_half_crashes"] for r in rows]
            hits = sum(r["flight"]["last_half_targets"] for r in rows)
            air = np.mean([r["flight"]["last_half_air_pct"] for r in rows])
            feeling = np.mean([r["mean_valence"] for r in rows])
            print(f"| {motor} | {rule} | {sum(crashes)} | {sum(r['early'] for r in rows)} |"
                  f" {hits} | {air:.2f}% | {feeling:+.5f} | {sum(r['offers'] for r in rows)} |"
                  f" {', '.join(map(str, crashes))} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=int, nargs="+")
    group.add_argument("--show", type=int, nargs="+")
    args = parser.parse_args()
    runs = []
    for number in args.run or args.show:
        path = SAVE / f"flight-loop-route-{number}.json"
        if args.run:
            row = run(number)
            path.write_text(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        else:
            row = json.loads(path.read_text())
        runs.append(row)
    show(runs)
