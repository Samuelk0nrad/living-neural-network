"""Development-only local hover on the public, anonymous 3D quad.

The target stays at launch. Native returns retain crashes, downtime and
relaunches. Hover credit ends permanently at the first contact.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ...worlds import quad
from ..wired import Wired
from . import anchors, archive, policy
from .rhythm import Rhythm

REFERENCES = ("zero", "trim", "expert")
HZ = 50
SHORT = 5 * HZ
ERRORS = ("xy_m", "abs_z_m", "speed_mps", "tilt_deg")


class _Hover(Wired):
    """Keep the original cable, physics, reward, reset and sensor cadence."""

    def __init__(self, seed):
        super().__init__("quad", seed)
        world = self._world

        def stay():
            world.target = quad.LAUNCH.copy()
            world.target_at = world.time + quad.TARGET_SECONDS
            world.near = 0.0

        world._new_target = stay
        stay()
        self._observation = self._flatten(world.sense())
        self.before = []
        self.rewards = []

    def _record(self):
        # Quad.step zeroes velocity at impact. Never record that frame or a relaunch.
        w = self._world
        if not w.crashes:
            self.before.append((*w.pos, *w.vel, w.rot[2, 2]))

    def apply(self, command):
        reward = self.step(command, ticks=2, on_tick=self._record)
        self.rewards.append(reward)
        return reward

    def reference(self, name):
        if name == "expert":
            return anchors._expert(self)
        if name == "zero":
            return np.zeros(self.motors)
        # Encode equal physical lift through both permutations and the signed cable.
        trim = quad.MASS * quad.GRAVITY / (2 * quad.F_MAX) - 1
        visible = self._wiring.to_brain({"rotors": np.full(4, trim)})
        command = np.empty(self.motors)
        for alias, indices in self._commands.items():
            command[indices] = visible[alias]
        return command


def _physical(before, ticks):
    """Summarize post-step states strictly preceding the first contact."""
    data = np.asarray(before, dtype=float).reshape(-1, 7)
    if len(data) > ticks or not np.isfinite(data).all():
        raise ValueError("Invalid pre-contact trajectory")
    offset = data[:, :3] - quad.LAUNCH
    xy = np.linalg.norm(offset[:, :2], axis=1)
    z = abs(offset[:, 2])
    speed = np.linalg.norm(data[:, 3:6], axis=1)
    tilt = np.degrees(np.arccos(np.clip(data[:, 6], -1, 1)))
    near = np.linalg.norm(offset, axis=1) < quad.REACH_DISTANCE
    stable = near & (z <= 0.2) & (speed <= 0.5) & (tilt <= 15)
    edges = np.diff(np.r_[False, stable, False].astype(int))
    longest = int((np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)).max(initial=0))
    # Use the full denominator even when contact truncated the trajectory.
    held = int(stable[HZ:].sum())
    short = int(stable[HZ:SHORT].sum())
    row = {
        "first_s": min(len(data) + 1, ticks) / HZ,
        "clear": len(data) == ticks,
        "clear_5s": len(data) >= SHORT,
        "stable_s": int(stable.sum()) / HZ,
        "stable_streak_s": longest / HZ,
        "stable_fraction": int(stable.sum()) / ticks,
        "stable_1s": longest >= HZ,
        "stable_5s": longest >= SHORT,
        "score": held / (ticks - HZ),
        "score_5s": short / (SHORT - HZ),
        "sustained": held == ticks - HZ,
        "sustained_5s": short == SHORT - HZ,
    }
    for key, values in zip(ERRORS, (xy, z, speed, tilt), strict=True):
        row["pre_mean_" + key] = float(values.mean()) if len(data) else None
        row["pre_peak_" + key] = float(values.max()) if len(data) else None
    return row


def _run(controller, bodies, seeds, delay, steps):
    """As in streaming.rollout with two fresh calls per 80 ms, including an odd final call."""
    feedback = np.zeros(len(bodies))
    pending = np.zeros((len(bodies), bodies[0].motors))
    driver = None
    if isinstance(controller, policy.Weights):
        driver = Rhythm(
            controller, len(bodies[0].observation), bodies[0].motors, seeds, score_intervals=(steps + 1) // 2
        )
        requests = np.ones(len(bodies), dtype=bool)
    for i in range(steps):
        if driver is None:
            command = [body.reference(controller) for body in bodies]
        else:
            x = np.stack([body.observation for body in bodies])
            command = driver.middle(x, feedback) if i % 2 else driver.start(x, feedback, requests=requests)
        applied = pending if delay else command
        feedback = np.array([b.apply(u) for b, u in zip(bodies, applied, strict=True)])
        if driver is not None and i % 2:
            _, feedback = driver.complete(feedback)
        pending = command


def evaluate(controller, seeds, delay=0, *, seconds=20):
    """Return one JSON-compatible row per seed, in input order.

    Supply policy.Weights, a checkpoint path, or a reference name. Only the
    physical trim and expert references have access to privileged information.
    At 5 or 20 seconds, score is the fraction of ticks after 1 s that are
    stable and precede contact. Sustained requires every such tick. The full
    reward averages native feedback over the requested horizon, even after
    contact. first_s includes the contact tick and is capped, so check clear.
    """
    if quad.DT != 1 / HZ or quad.REACH_DISTANCE != 0.4:
        raise RuntimeError("The public quad timing or reach radius changed")
    if isinstance(delay, bool) or not isinstance(delay, (int, np.integer)) or delay not in (0, 40):
        raise ValueError("Expected 0 or 40 ms motor delay")
    if not isinstance(seconds, (int, np.integer)) or seconds not in (5, 20):
        raise ValueError("Expected a 5 or 20 second visit")
    try:
        seeds = tuple(seeds)
    except TypeError as exc:
        raise ValueError("Expected a sequence of starts") from exc
    if (
        not seeds
        or any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Expected distinct nonnegative integer starts")
    if not isinstance(controller, policy.Weights):
        if not isinstance(controller, (str, Path)):
            raise TypeError("Expected public weights, checkpoint path or reference")
        if controller not in REFERENCES:
            controller, _ = policy.load(controller)
    seeds = tuple(map(int, seeds))
    bodies = [_Hover(seed) for seed in seeds]
    ticks = int(seconds) * HZ
    _run(controller, bodies, seeds, delay, ticks // 2)
    rows = []
    for seed, body in zip(seeds, bodies, strict=True):
        rewards = np.asarray(body.rewards)
        if body._wiring.faults or len(rewards) * 2 != ticks or not np.isfinite(rewards).all():
            raise RuntimeError("Invalid quad visit")
        rows.append(
            dict(
                seed=seed,
                delay_ms=int(delay),
                seconds=int(seconds),
                crashes=body.crashes,
                reward=float(rewards.mean()),
                reward_1s=float(rewards[: HZ // 2].mean()),
                reward_5s=float(rewards[: SHORT // 2].mean()),
                **_physical(body.before, ticks),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controller", nargs="+", help="Public checkpoint path, zero, trim or expert")
    parser.add_argument("--start", type=int, default=2265000)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--seconds", type=int, choices=(5, 20), default=20)
    parser.add_argument("--delay", type=int, choices=(0, 40), nargs="+", default=(0, 40))
    args = parser.parse_args()
    seeds = range(args.start, args.start + args.n)
    for name in args.controller:
        digest = None if name in REFERENCES else archive.digest(name)
        for delay in args.delay:
            for row in evaluate(name, seeds, delay, seconds=args.seconds):
                print(json.dumps(dict(controller=name, sha256=digest, **row), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
