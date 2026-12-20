"""Replay both anonymous-wire models on the first reserved rover life at physical tick rate."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from ..transfer import TICKS
from ..worlds.base import DT
from . import demo, joint
from .lifetime import ROUTE, STEPS, lifetime
from .results import FOLDER, read
from .rover import Rover
from .value import ValueAgent
from .wire_memory import WireAgent, WireMemory

INIT = 170
SEED = 24000
ARCHIVES = {"fixed": "fixed-switch-170.npz", "learned": "wire-switch-170.npz"}


class Recorder(Rover):
    """Observe the simulator after each step. No ground-truth pose enters the policy."""

    def __init__(self, seed, delayed):
        super().__init__(seed, delayed)
        self.frames = [self.pose()]

    def pose(self):
        # Record metres relative to the goal and the actual axle heading in radians.
        x, y = -self.observation
        return [round(float(z), 6) for z in (x, y, self._heading)]

    def _tick(self, requested):
        reward = super()._tick(requested)
        self.frames.append(self.pose())
        return reward


def record(model, method, seed):
    agent_type = WireAgent if isinstance(model, WireMemory) else ValueAgent
    agent = agent_type(deepcopy(model), method, seed)
    bodies = [Recorder(seed + i * 100_000, i == 1) for i in range(3)]
    visits = lifetime(agent, seed, bodies, grid=False, reward=True)
    offsets = [0] * len(bodies)
    series = []
    for idx, visit in zip(ROUTE, visits, strict=True):
        first = offsets[idx]
        offsets[idx] += STEPS * TICKS
        frames = bodies[idx].frames[first : offsets[idx] + 1]
        if len(frames) != STEPS * TICKS + 1:
            raise ValueError("Missing simulator frame")
        series.append({"summary": visit, "pose": frames})
    return series


def replay(directory, *, fit=False):
    reference = next(r for r in read("fresh")["runs"] if r["program"] == "joint" and r["init"] == INIT)
    cases = {}
    for key, archive in ARCHIVES.items():
        path = directory / archive
        learned = key == "learned"
        if fit:
            model, _ = joint.fit(INIT, learned=learned, switched=True)
            demo.save(model, path)
        model = demo.load(path, wire=learned)
        for method in joint.METHODS:
            name = key + "_" + method
            series = record(model, method, SEED)
            original = next(t for t in reference["cases"][name]["trials"] if t["seed"] == SEED)
            if [r["summary"] for r in series] != original["visits"]:
                raise ValueError(f"{name} did not reproduce the original paired life")
            cases[name] = series
    return {"init": INIT, "seed": SEED, "step_ms": round(1000 * DT), "cases": cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights", type=Path, default=FOLDER, help="Directory holding the two pretrained archives")
    source.add_argument("--train-to", type=Path, help="Recreate both archives in this directory before replaying")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.train_to or args.weights, fit=args.train_to is not None)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
