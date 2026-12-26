"""Matched public, full-rate, frozen controller visits. Run from the repository root."""

import argparse
import gzip
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import batched
from pathlib import Path

import numpy as np

from lab.continual import motion_check
from lab.continual.loop import arm_probe, policy
from lab.continual.loop.rhythm import Rhythm
from lab.worlds.base import DT

BODIES = ("polar", "tray", "raw_drone", "arm", "tracker", "rover", "arm2", "arm4")
SWITCH = ("arm", "tracker", "rover")
CHANGES = ("reverse_all", "reverse_one", "strength", "swap")
DELAYS = (0, 40)
RATE = 25  # two 20 ms physical ticks per packet


def _distance(name, body):
    if name == "polar":
        offset = body.target - body.hand
    elif name == "tray":
        offset = body.target - body.position
    elif name == "rover":
        offset = body.observation
    else:
        world = body._world
        point = world._reach(world.angles) if name == "arm" else world.pos
        offset = world.target - point
    return np.linalg.norm(offset)


class Body:
    """Only the observer sees world coordinates or native crash counters."""

    def __init__(self, name, seed):
        self.body = motion_check.body(name, seed)
        self.name = name
        self.ticks = self.risk = 0
        self.events = []
        self.down = 0

    def observe_tick(self):
        self.ticks += 1
        if self.name == "raw_drone":
            world = self.body._world
            recovering, self.down = self.down, world.down
            if recovering:
                self.distance.append(np.nan)
                return
            self.risk += 1
            if world.crashes > len(self.events):
                self.events.append(self.ticks)
                self.distance.append(np.nan)
                return
        self.distance.append(_distance(self.name, self.body))

    def step(self, action):
        self.distance = []
        reward = self.body.step(action, ticks=2, on_tick=self.observe_tick)
        return reward, self.distance

    def events_row(self):
        if getattr(getattr(self.body, "_wiring", None), "faults", 0):
            raise ValueError("Cable fault")
        if self.name != "raw_drone":
            return {}
        if self.body.crashes != len(self.events):
            raise ValueError("Inconsistent crash counter")
        return {
            "contacts": len(self.events),
            "contact_ticks": self.events,
            "clear": not self.events,
            "first_s": (self.events[0] if self.events else self.ticks) / 50,
            "risk_ticks": self.risk,
            "survived_ticks": self.risk - len(self.events),
        }


class Visit:
    """One homogeneous batch. Fork its entire pending queue, simulator and policy history."""

    def __init__(self, net, name, seeds, delay, steps, stride):
        self.seeds, self.delay, self.name, self.stride = seeds, delay, name, stride
        self.net = net
        self.batch = len(seeds)
        if name in ("arm2", "arm4"):
            targets = np.stack([arm_probe.goal(s) for s in seeds])
            motors = int(name[-1])
            # Apply the delay in one place, outside the anonymous motor cable.
            self.arms = arm_probe.Arms(motors, 0, seeds, targets)
            self.bodies = None
        else:
            self.bodies = [Body(name, s) for s in seeds]
            motors = self.bodies[0].body.motors
        self.x = self.observe()
        self.pending = np.zeros((self.batch, motors), np.float32)
        self.feedback = np.zeros(self.batch)
        self.requests = np.ones(self.batch, bool)
        self.driver = None
        if net is not None:
            self.driver = Rhythm(net, self.x.shape[1], motors, seeds, score_intervals=(steps + 1) // 2)
        self.i = 0
        self.reward = np.zeros((steps, self.batch))
        self.distance = np.zeros((steps * 2, self.batch))
        self.power = np.zeros_like(self.reward)
        self.energy = np.zeros((steps, self.batch, 3))
        self.ports = np.stack([np.random.default_rng([s, 5010500]).permutation(motors) for s in seeds])

    def observe(self):
        if self.bodies is None:
            return self.arms.observe("full")
        return np.stack([v.body.observation for v in self.bodies])

    def fork(self):
        return deepcopy(self, {id(self.net): self.net})

    def transmit(self, command, mode):
        if mode == "steady":
            return command
        if mode == "reverse_all":
            return -command
        sent = command.copy()
        ids = np.arange(self.batch)
        a, b = self.ports[:, 0], self.ports[:, 1]
        if mode == "swap":
            sent[ids, a], sent[ids, b] = command[ids, b], command[ids, a]
        elif mode in ("strength", "reverse_one"):
            sent[ids, a] *= 0.25 if mode == "strength" else -1
        else:
            raise ValueError("Unknown motor change")
        return sent

    def run(self, stop, mode="steady"):
        for t in range(self.i, stop):
            if self.driver is None:
                command = np.zeros_like(self.pending)
            elif t % 2:
                command = self.driver.middle(self.x, self.feedback)
            else:
                command = self.driver.start(self.x, self.feedback, requests=self.requests)
            query = self.driver is not None and t % self.stride == 0
            if query:
                prediction = self.driver.agent.forecast(command)[0].astype(float)
            self.power[t] = np.square(command.astype(float)).mean(1)
            sent = self.transmit(command, mode)
            active, self.pending = (self.pending if self.delay else sent), sent
            if self.bodies is None:
                distances = self.arms.step(active)
                self.reward[t] = arm_probe.reward(distances)
            else:
                scores, pairs = zip(*(v.step(u) for v, u in zip(self.bodies, active, strict=True)), strict=True)
                self.reward[t] = scores
                distances = np.asarray(pairs).T
            self.distance[2 * t : 2 * t + 2] = distances
            self.feedback = self.reward[t]
            if self.driver is not None and t % 2:
                _, self.feedback = self.driver.complete(self.feedback)
            after = self.observe()
            if query:
                actual = after - self.x
                for j, x in enumerate((actual, prediction, prediction - actual)):
                    self.energy[t, :, j] = np.square(x).sum(1)
            self.x = after
        self.i = stop
        return self

    def rows(self, mode, cut):
        if self.i != len(self.reward) or not np.isfinite(self.reward).all() or (abs(self.reward) > 1).any():
            raise ValueError("Invalid or incomplete reward history")
        for i, seed in enumerate(self.seeds):
            r, d = self.reward[:, i], self.distance[:, i]
            events = self.bodies[i].events_row() if self.bodies is not None else {}
            good = d[~np.isnan(d)]
            if len(good) != events.get("survived_ticks", len(d)) or not np.isfinite(good).all():
                raise ValueError("Unexpected missing physical ticks")
            last = d[-50:]
            n = {"reverse_one": 1, "strength": 1, "swap": 2}.get(mode, 0)
            ports = self.ports[i, :n].tolist()
            row = {
                "body": self.name,
                "delay_ms": self.delay,
                "seed": seed,
                "mode": mode,
                "ports": ports,
                "reward": float(r.mean()),
                "pre": float(r[:cut].mean()),
                "post": float(r[cut:].mean()),
                "post_early": float(r[cut : cut + 2 * RATE].mean()),
                "last_1s": float(r[-RATE:].mean()),
                "power": float(self.power[:, i].mean()),
                "distance_m": float(good.mean()) if len(good) else None,
                "last_mean_m": float(last.mean()) if np.isfinite(last).all() else None,
                "last_max_m": float(last.max()) if np.isfinite(last).all() else None,
                "held_10cm": bool((last <= 0.1).all()),
                "within_10cm": float((d <= 0.1).mean()),
                **events,
            }
            if self.driver is not None:
                for key, sl in (("forecast", slice(None)), ("post_forecast", slice(cut, None))):
                    actual, predicted, error = self.energy[sl, i].sum(0).tolist()
                    row[key] = {
                        "actual_ss": actual,
                        "predicted_ss": predicted,
                        "error_ss": error,
                        "skill": 1 - error / actual if actual else None,
                    }
            yield row


def trial(net, name, seeds, delay, seconds, changes=(), stride=1, *, visit=Visit):
    steps = seconds * RATE
    cut = steps // 2
    prefix = visit(net, name, seeds, delay, steps, stride).run(cut)
    steady = list((prefix.fork() if changes else prefix).run(steps).rows("steady", cut))
    yield from steady
    for mode in changes:
        changed = prefix.fork().run(steps, mode)
        for ref, row in zip(steady, changed.rows(mode, cut), strict=True):
            if ref["pre"] != row["pre"]:
                raise ValueError("Different intervention histories")
            for key in ("post", "post_early", "last_1s"):
                row[key + "_delta"] = row[key] - ref[key]
            yield row


def _options(plan):
    fields = {"entries", "seeds", "seconds", "batch", "bodies", "switch", "changes", "stride"}
    if set(plan) - fields or DT != 0.02:
        raise ValueError("Unexpected plan key or simulator clock")
    entries, seeds = plan["entries"], plan["seeds"]
    bodies = plan.get("bodies", list(BODIES))
    switch = plan.get("switch", [b for b in SWITCH if b in bodies])
    changes = plan.get("changes", list(CHANGES[:2]))
    seconds, batch, stride = plan.get("seconds", 20), plan.get("batch", 8), plan.get("stride", 1)
    if not entries or any(not isinstance(e["case"], str) or not e["case"] for e in entries):
        raise ValueError("Expected named controllers")
    if len({e["case"] for e in entries}) != len(entries):
        raise ValueError("Duplicate controller")
    if not seeds or any(type(s) is not int or s < 5010500 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct public starts >= 5010500")
    for group, allowed in ((bodies, BODIES), (switch, bodies), (changes, CHANGES)):
        if not isinstance(group, list) or set(group) - set(allowed) or len(set(group)) != len(group):
            raise ValueError("Invalid or duplicate body or change")
    if not bodies or any(type(n) is not int or n < 1 for n in (batch, seconds, stride)) or stride > seconds * RATE // 2:
        raise ValueError("Invalid body selection, duration, batch or sampling stride")
    return {
        "seeds": seeds,
        "seconds": seconds,
        "batch": batch,
        "bodies": bodies,
        "switch": switch,
        "changes": changes,
        "stride": stride,
        "delays_ms": DELAYS,
        "cut_commands": seconds * RATE // 2,
        "command_ms": 40,
        "tick_ms": 20,
    }


def _load(entry):
    if set(entry) != {"case", "file", "digest"}:
        raise ValueError("Expected a case, file and digest")
    if entry["file"] == "zero":
        if entry["case"] != "zero" or entry["digest"] is not None:
            raise ValueError("Invalid zero reference")
        return None, None
    data = Path(entry["file"]).read_bytes()
    if entry["case"] == "zero" or hashlib.sha256(data).hexdigest() != entry["digest"]:
        raise ValueError("Unexpected checkpoint")
    net, metadata = policy.load(io.BytesIO(data))
    return net, metadata["recipe"]["seed"]


def measure(plan):
    option = _options(plan)
    trials = {}
    for entry in plan["entries"]:
        net, fit = _load(entry)
        rows = []
        for body in option["bodies"]:
            modes = option["changes"] if body in option["switch"] else ()
            for delay in DELAYS:
                for seeds in batched(option["seeds"], option["batch"]):
                    rows.extend(trial(net, body, seeds, delay, option["seconds"], modes, option["stride"]))
        trials[entry["case"]] = {"sha256": entry["digest"], "fit": fit, "rows": rows}
    return {"schema": 1, **option, "trials": trials}


def measure_parallel(plan, jobs, run=measure):
    """Match serial ordering, stage each frozen controller on one worker."""
    if type(jobs) is not int or jobs < 1:
        raise ValueError("Expected a positive worker count")
    entries = plan["entries"]
    if jobs == 1 or len(entries) <= 1:
        return run(plan)
    if len({item["case"] for item in entries}) != len(entries):
        raise ValueError("Duplicate controller")
    pieces = [dict(plan, entries=[e]) for e in entries]
    with ProcessPoolExecutor(max_workers=min(jobs, len(pieces))) as workers:
        output = workers.map(run, pieces)
        result = next(output)
        options = {k: v for k, v in result.items() if k != "trials"}
        for packet in output:
            trials = packet.pop("trials")
            if options != packet or trials.keys() & result["trials"].keys():
                raise ValueError("Inconsistent parallel trials")
            result["trials"].update(trials)
        return result


def evaluate(plan, out, *, replay=False, jobs=1, run=measure):
    if out.exists() != replay:
        raise ValueError("Use a fresh output, or --replay with an existing archive")
    data = measure_parallel(plan, jobs, run)
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    if replay:
        if gzip.decompress(out.read_bytes()) != raw:
            raise ValueError("Different public replay")
    else:
        out.parent.mkdir(exist_ok=True, parents=True)
        with out.open("xb") as file:
            file.write(gzip.compress(raw, mtime=0))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = evaluate(json.loads(args.plan.read_text()), args.out, replay=args.replay, jobs=args.jobs)
    visits = sum(len(v["rows"]) for v in result["trials"].values())
    print("Replayed" if args.replay else "Measured", len(result["trials"]), "controllers", visits, "visits")
