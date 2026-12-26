"""Development only. Paired, multi-joint reaches with anonymous sensors and motors."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from ...worlds.arm import DT, JOINT_SPEED, LAG, LIMITS
from . import archive, batch_scale, rhythm

SEEDS = tuple(range(2201000, 2201096))
MOTORS = (2, 4)
DELAYS = (0, 40)
CASES = ("parent", "extended", "long_run")
MODES = ("full", "fixed_hand", "fixed_joints", "no_reward", "rotated")
FIELDS = ("reward", "late_distance", "late_max", "power")
CYCLES = 100  # 8 s, with two 40 ms commands per cycle
LATE = 50  # final 1 s at 20 ms per tick
RADIUS = 0.1


def geometry(motors):
    """Split each link in two, with new hinges initially straight."""
    if motors == 2:
        return np.array([0.5, 1.5]), LIMITS
    if motors == 4:
        hinge = [-1.4, 1.4]
        return np.array([0.5, 0.0, 1.5, 0.0]), np.array([LIMITS[0], hinge, LIMITS[1], hinge])
    raise ValueError("Use the two-link arm or its four-link extension")


def links(angles):
    headings = np.cumsum(angles, axis=-1)
    return np.stack((np.cos(headings), np.sin(headings)), -1) / headings.shape[-1]


def single_joint(motors, target):
    """Lower bound on distance with all but one joint fixed, even ignoring stops."""
    segments = links(geometry(motors)[0])
    pivots = np.cumsum(segments, axis=0) - segments
    radii = np.linalg.norm(segments.sum(0) - pivots, axis=-1)
    return np.abs(np.linalg.norm(target[..., None, :] - pivots, axis=-1) - radii).min(-1)


def goal(seed):
    """The same feasible point for both arms. Never sample based on an agent's behavior."""
    rng = np.random.default_rng([seed, 2201])
    for _ in range(1000):
        angles = rng.uniform(*LIMITS.T)
        target = links(angles).sum(0)
        if all(single_joint(n, target) > 0.15 for n in MOTORS):
            return target
    raise RuntimeError("Could not draw a multi-joint reach")


def cable(seeds, size, key):
    rows = [np.random.default_rng([s, key]) for s in seeds]
    return np.stack([r.permutation(size) for r in rows]), np.stack([r.choice([-1.0, 1.0], size) for r in rows])


class Arms:
    """Batched serial chains with the project's joint-speed servos and one stationary goal."""

    def __init__(self, motors, delay, seeds, targets):
        if delay not in DELAYS:
            raise ValueError("Use immediate or 40 ms delayed commands")
        initial, self.limits = geometry(motors)
        self.angles = np.tile(initial, (len(seeds), 1))
        self.speed = np.zeros_like(self.angles)
        self.pending = np.zeros_like(self.angles)
        self.delay = delay
        self.targets = targets
        self.sensors = cable(seeds, 3 * motors + 2, 2202)
        self.motors = cable(seeds, motors, 2203)
        self.initial = self.sense()

    def offset(self):
        return self.targets - links(self.angles).sum(1)

    def sense(self):
        return np.concatenate((np.sin(self.angles), np.cos(self.angles), self.speed / JOINT_SPEED, self.offset()), 1)

    def observe(self, mode):
        x = self.sense()
        if mode == "fixed_hand":
            x[:, -2:] = self.initial[:, -2:]
        elif mode == "fixed_joints":
            x[:, :-2] = self.initial[:, :-2]
        order, signs = self.sensors
        return np.take_along_axis(x, order, axis=1) * signs

    def step(self, command, *, rotate=False):
        order, signs = self.motors
        issued = np.take_along_axis(command, order, axis=1) * signs
        if rotate:
            issued = np.roll(issued, 1, axis=1)
        applied = self.pending if self.delay else issued
        self.pending = issued
        desired = JOINT_SPEED * np.clip(applied, -1, 1)
        distances = []
        for _ in range(2):
            self.speed += (desired - self.speed) * DT / LAG
            self.angles += self.speed * DT
            limited = np.clip(self.angles, *self.limits.T)
            self.speed[limited != self.angles] = 0
            self.angles = limited
            distances.append(np.linalg.norm(self.offset(), axis=1))
        return np.stack(distances)


def reward(distance):
    return (1 - 2 * np.tanh(distance / 0.4)).mean(0)


def scores(distance, power):
    d = np.concatenate(distance, axis=0)
    late = d[-LATE:]
    return np.stack((reward(d), late.mean(0), late.max(0), np.mean(power, axis=0)), -1)


def visit(net, motors, delay, seeds, targets, mode):
    """Only real packets reach the controller. A rotated replay never feeds it data."""
    if mode not in MODES[:-1]:
        raise ValueError("Replay is measured alongside full feedback")
    world = Arms(motors, delay, seeds, targets)
    shadow = Arms(motors, delay, seeds, targets) if mode == "full" else None
    driver = rhythm.Rhythm(net, 3 * motors + 2, motors, seeds, score_intervals=CYCLES)
    always = np.ones(len(seeds), bool)
    zero = np.zeros(len(seeds))
    trace, replay, power = [], [], []

    def advance(command):
        trace.append(world.step(command))
        if shadow is not None:
            replay.append(shadow.step(command, rotate=True))
        power.append(np.mean(command.astype(float) ** 2, axis=1))
        return zero if mode == "no_reward" else reward(trace[-1])

    feedback = zero
    for _ in range(CYCLES):
        early = advance(driver.start(world.observe(mode), feedback, requests=always))
        late = advance(driver.middle(world.observe(mode), early))
        _, feedback = driver.complete(late)
    rows = {mode: scores(trace, power)}
    if shadow is not None:
        rows["rotated"] = scores(replay, power)
    return rows


def collect(seeds=SEEDS):
    targets = np.stack([goal(s) for s in seeds])
    bounds = np.stack([single_joint(n, targets) for n in MOTORS])
    zero = np.linalg.norm(targets - links(geometry(2)[0]).sum(0), axis=1)
    models = {case: batch_scale.model(case) for case in CASES}
    digests = [archive.digest(batch_scale.path(case)) for case in CASES]
    values = np.full((len(MOTORS), len(DELAYS), len(CASES), len(MODES), len(seeds), len(FIELDS)), np.nan)
    for i, j, k in product(range(len(MOTORS)), range(len(DELAYS)), range(len(CASES))):
        n, delay, case = MOTORS[i], DELAYS[j], CASES[k]
        for mode in MODES[:-1]:
            for label, rows in visit(models[case], n, delay, seeds, targets, mode).items():
                values[i, j, k, MODES.index(label)] = rows
        print(n, delay, case, "done", flush=True)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite visit")
    return {
        "seeds": seeds,
        "targets": targets,
        "single": bounds,
        "zero": zero,
        "motors": MOTORS,
        "delays": DELAYS,
        "cases": CASES,
        "modes": MODES,
        "fields": FIELDS,
        "sha256": digests,
        "values": values,
        "fit": batch_scale.FIT,
        "cycles": CYCLES,
        "late_ticks": LATE,
        "radius": RADIUS,
    }


def report(data):
    start_radius = np.linalg.norm(links(geometry(2)[0]).sum(0))
    inward = np.linalg.norm(data["targets"], axis=1) < start_radius
    print("zero distance", data["zero"].mean(), "zero reward", reward(data["zero"]))
    print("targets inward", inward.sum(), "outward", (~inward).sum())
    print("motors delay case mode reward late_distance beat_single mean_within held held_inward held_outward power")
    for n, bound, group in zip(MOTORS, data["single"], data["values"], strict=True):
        print(n, "optimistic single-joint mean distance", bound.mean())
        for delay, cases in zip(DELAYS, group, strict=True):
            for case, modes in zip(CASES, cases, strict=True):
                for mode, rows in zip(MODES, modes, strict=True):
                    r, dist, worst, power = rows.T
                    held = worst <= RADIUS
                    print(
                        n,
                        delay,
                        case,
                        mode,
                        f"{r.mean():+.4f}",
                        f"{dist.mean():.4f}",
                        (dist < bound).sum(),
                        (dist <= RADIUS).sum(),
                        held.sum(),
                        held[inward].sum(),
                        held[~inward].sum(),
                        f"{power.mean():.4f}",
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error("Choose a fresh output file")
    data = collect()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as file:
            np.savez_compressed(file, **data)
    report(data)
