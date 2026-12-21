"""Audit how much time the pendulum actually spent upright. Never enter control or selection."""

import json
from functools import partial
from pathlib import Path

import numpy as np

from ..worlds.base import DT
from . import command_interval, control_selection, demo, latency_check, selection
from . import motion_check as study
from .run import arguments, run
from .wheel import Wheel

LIMITS = (10, 15, 30)
SOURCE = study.SOURCE.with_name("wheel-balance.json")


class ObservedWheel(Wheel):
    def __init__(self, seed):
        super().__init__(seed)
        self.angles = []

    def step(self, action, **kwargs):
        return super().step(action, on_tick=lambda: self.angles.append(self.angle), **kwargs)


def balance(angles, degrees):
    """Count complete time bins inside the requested cone, including repeat visits."""
    theta = np.asarray(angles)
    if theta.shape != (command_interval.DURATION,) or not np.isfinite(theta).all():
        raise ValueError("Expected one finite angle per physics tick")
    inside = np.cos(theta) >= np.cos(np.radians(degrees))
    outside = np.flatnonzero(~inside)
    gaps = np.diff(np.r_[-1, outside, len(inside)]) - 1
    return {"inside": int(inside.sum()), "first": int(gaps[0]), "longest": int(gaps.max())}


def measure(init, archives):
    raw = json.loads(study.SOURCE.read_text())
    rows = []
    for case, (variant, ticks, calibration, mode) in study.CASES.items():
        run_data = next(r for r in raw["runs"] if r["case"] == case and r["init"] == init)
        net = transform = None
        if variant:
            base = demo.load(archives / study.checkpoint(case, init), centered=True)
            net = selection.configure(base, calibration)
            transform = partial(control_selection.transform, mode=mode)
        for t in run_data["trials"]:
            if t["body"] != "wheel":
                continue
            seed = t["seed"]
            wheel = ObservedWheel(seed)
            seen = latency_check.rollout(net, wheel, "wheel", seed, "trials", ticks, transform=transform)
            if seen != t:
                raise ValueError("Wheel audit differs from the original trajectory")
            rows.append({"case": case, "seed": seed, "times": {str(d): balance(wheel.angles, d) for d in LIMITS}})
    if [(r["case"], r["seed"]) for r in rows] != [(c, i) for c in study.CASES for i in study.seeds(init)]:
        raise ValueError("Expected all ordinary wheel visits")
    return {"init": init, "trials": rows}


def report(raw):
    labels = {"effect": "Motion difference", "original": "Previous 80 ms", "neutral": "Zero commands"}
    lines = [
        "# How long did the wheel stay upright?",
        "",
        "This diagnostic follows the first live comparison. It has no role",
        "in selecting the controller. An arm can score well near the top",
        "of a swing even if the motor never keeps it there. We replayed",
        "the 96 ordinary visits per controller from the [motion test](motion-results.md)",
        "and checked each reward record before measuring the angle.",
        "",
        "Each tick counts as 20 ms if it ends in the given range around",
        "upright. The average time includes every re-entry. First counts",
        "only ticks before leaving the range for the first time. Longest",
        "counts the longest uninterrupted stay, including a later recovery.",
        "The last two columns count visits that stayed in range for the",
        "first two seconds or for the entire trial. A visit lasts 20 seconds.",
        "",
        "| Range | Controller | Total time | First stay | Longest stay | First 2 s | Full 20 s |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if raw["dt"] != DT or tuple(raw["limits"]) != LIMITS or [r["init"] for r in raw["runs"]] != list(study.INITS):
        raise ValueError("Unrecognized balance panel")
    for d in LIMITS:
        for case, label in labels.items():
            samples = [v for r in raw["runs"] for v in r["trials"] if v["case"] == case]
            if [r["seed"] for r in samples] != [seed for i in study.INITS for seed in study.seeds(i)]:
                raise ValueError("Missing or repeated wheel trial")
            times = np.array([[v["times"][str(d)][k] for k in ("inside", "first", "longest")] for v in samples])
            mean = times.mean(axis=0) * DT
            first = times[:, 1] * DT
            lines.append(
                f"| ±{d}° | {label} | {mean[0]:.3f} s | {mean[1]:.3f} s | {mean[2]:.3f} s | "
                f"{(first >= 2).sum()}/96 | {(first >= 20).sum()}/96 |"
            )
    lines += [
        "",
        "[Saved durations](./data/wheel-balance.json) · [Code](../../lab/continual/wheel_balance.py) · [Physics](wheel.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    args = parser.parse_args()
    run(args, [(i, args.archives) for i in study.INITS], measure, dt=DT, limits=LIMITS)
    print(report(json.loads(args.output.read_text())), end="")
