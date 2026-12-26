"""Matched public visits with additional anonymous sensor readings. NumPy only."""

import argparse
import json
from functools import partial
from itertools import batched
from pathlib import Path

import numpy as np

from lab.continual.loop import local_visits as visits
from lab.worlds.drone import ARM

START = 5010700
BODIES = ("raw_drone", "polar", "tracker", "tray")
SIZES = {"sine": (1, 8), "constant": (1, 8, 12, 26), "echo": (2, 8), "rays": (12, 26)}
READINGS = {f"{kind}{n}": (kind, n) for kind, sizes in SIZES.items() for n in sizes}
COMMON = tuple(k for k in READINGS if not k.startswith("rays"))
RAYS = tuple(k for k in READINGS if k.startswith("rays"))


def proximity(pos, tilt, count):
    """Planar wall ranges inside the public drone's crash bounds, scaled from the airframe."""
    angle = tilt[:, None] + np.arange(count) * (2 * np.pi / count)
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    wall = np.where(direction > 0, (2.2, 3.2), (-2.2, 0.05))
    distance = np.full_like(direction, np.inf)
    np.divide(wall - pos[:, None], direction, out=distance, where=np.abs(direction) > 1e-9)
    return 1 - np.clip(distance.min(-1) - ARM, 0, 4) / 4


class Visit(visits.Visit):
    """Append signed scalars. No wire identities, metadata or interventions enter the policy."""

    def __init__(self, net, name, seeds, delay, steps, stride, *, condition="original"):
        if name not in BODIES or (condition in RAYS and name != "raw_drone"):
            raise ValueError("Invalid body or readings")
        if min(seeds) < START:
            raise ValueError("Use public starts >= 5010700")
        self.kind = condition
        if condition != "original":
            if condition not in READINGS:
                raise ValueError("Unknown readings")
            self.kind, self.count = READINGS[condition]
            # Fixed draws per start make smaller signal banks prefixes of larger ones.
            draws = np.stack([np.random.default_rng([s, START]).random((4, 26)) for s in seeds])
            signs, levels, phase, frequency = draws[:, :, : self.count].transpose(1, 0, 2)
            self.sign = np.where(signs < 0.5, -1.0, 1.0)
            self.level = levels
            self.phase = 2 * np.pi * phase
            self.omega = 2 * np.pi * (0.1 + 0.9 * frequency)
            self.history = np.zeros_like(self.sign)
        super().__init__(net, name, seeds, delay, steps, stride)

    def transmit(self, command, mode):
        if self.kind == "echo":
            # Only previously sent commands are visible at the next packet.
            self.history[:, 2:] = self.history[:, :-2].copy()
            self.history[:, :2] = command
        return super().transmit(command, mode)

    def observe(self):
        x = super().observe()
        if self.kind == "original":
            return x
        if self.kind == "sine":
            elapsed = self.bodies[0].ticks * visits.DT
            extra = 0.7 * np.sin(self.phase + self.omega * elapsed)
        elif self.kind == "constant":
            extra = self.level
        elif self.kind == "echo":
            extra = self.history
        else:
            worlds = [v.body._world for v in self.bodies]
            extra = proximity(np.stack([w.pos for w in worlds]), np.array([w.tilt for w in worlds]), self.count)
        return np.concatenate((x, self.sign * extra), axis=1)


def trial(net, name, seeds, delay, seconds, *, stride=1, conditions=COMMON + RAYS):
    """One no-channel reference and all applicable paired visits on identical starts."""
    for condition in ("original", *conditions):
        if condition in RAYS and name != "raw_drone":
            continue
        visit = partial(Visit, condition=condition)
        rows = list(visits.trial(net, name, seeds, delay, seconds, stride=stride, visit=visit))
        if condition == "original":
            reference = rows
        for row, base in zip(rows, reference, strict=True):
            yield dict(row, condition=condition, reward_delta=row["reward"] - base["reward"])


def measure(plan):
    options = dict(plan)
    conditions = options.pop("conditions", None)
    options.setdefault("bodies", list(BODIES))
    options.setdefault("switch", [])
    options.setdefault("changes", [])
    opt = visits._options(options)
    if opt["switch"] or opt["changes"] or set(opt["bodies"]) - set(BODIES) or min(opt["seeds"]) < START:
        raise ValueError("Use steady visits on supported bodies and public starts >= 5010700")
    allowed = COMMON + (RAYS if "raw_drone" in opt["bodies"] else ())
    if "conditions" not in plan:
        conditions = list(allowed)
    if not isinstance(conditions, list) or set(conditions) - set(allowed) or len(conditions) != len(set(conditions)):
        raise ValueError("Invalid or duplicate readings")
    trials = {}
    for entry in options["entries"]:
        net, fit = visits._load(entry)
        rows = []
        for body in opt["bodies"]:
            for delay in visits.DELAYS:
                for seeds in batched(opt["seeds"], opt["batch"]):
                    rows.extend(
                        trial(net, body, seeds, delay, opt["seconds"], stride=opt["stride"], conditions=conditions)
                    )
        trials[entry["case"]] = {"sha256": entry["digest"], "fit": fit, "rows": rows}
    return {"schema": 1, **opt, "conditions": ["original", *conditions], "trials": trials}


def evaluate(plan, out, *, replay=False, jobs=1):
    return visits.evaluate(plan, out, replay=replay, jobs=jobs, run=measure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    data = evaluate(json.loads(args.plan.read_text()), args.out, replay=args.replay, jobs=args.jobs)
    for case, record in data["trials"].items():
        print(case, len(record["rows"]), "visits")
