"""Development only. Measure control authority on the native rotor bodies."""

import json
from copy import deepcopy

import numpy as np

from ...worlds import drone, quad
from .. import motion_check
from . import anchors, cohort, demo_training, live_files
from .rhythm import Rhythm

STARTS = tuple(range(2203000, 2203008))
BODIES = ("raw_drone", "quad")
MODELS = ("r12-long-changing", "r12-flight-long", "persistent")
REFERENCES = ("zero", "trim", "expert")
INTERVENTIONS = ("flip_one", "no_torque", "expert_lift", "expert_torque")
PLANAR_FLIPS = ("flip_other", "flip_both")
TREATMENTS = {"raw_drone": (*INTERVENTIONS, *PLANAR_FLIPS), "quad": INTERVENTIONS}
CYCLES = 250


def cable(body):
    """Return row-vector map from anonymous commands to physical rotors without sending any."""
    wiring = deepcopy(body._wiring)
    rows = []
    for u in np.eye(body.motors):
        commands = {alias: u[indices] for alias, indices in body._commands.items()}
        rows.append(wiring.to_body(commands, body._actuators)["rotors"])
    matrix = np.stack(rows)
    if wiring.faults or not np.array_equal(matrix @ matrix.T, np.eye(body.motors)):
        raise ValueError("Expected a signed permutation of healthy rotors")
    return matrix


def trim(name):
    """Steady command that balances weight at rest, before any actuator lag."""
    if name == "raw_drone":
        return drone.MASS * drone.GRAVITY / drone.ROTOR_MAX - 1
    if name == "quad":
        return quad.MASS * quad.GRAVITY / (2 * quad.F_MAX) - 1
    raise ValueError("Unknown rotor body")


def substitute(learned, reference, intervention):
    """Swap one physical command component before clipping. Diagnostic use only."""
    if intervention == "expert_lift":
        collective, differential = reference, learned
    elif intervention == "expert_torque":
        collective, differential = learned, reference
    else:
        raise ValueError("Unknown substitution")
    mixed = collective.mean() + (differential - differential.mean())
    return np.clip(mixed, -1, 1), bool(np.any(abs(mixed) > 1))


class Visit:
    def __init__(self, name, seed):
        self.body = motion_check.body(name, seed)
        self.name = name
        self.matrix = cable(self.body)
        self.pending = np.zeros(self.body.motors)
        self.initial_target = self.body._world.target.copy()
        self.down = self.body._world.down
        self.target_tick = None
        self.crashes = []
        self.ticks = self.clipped = self.near = 0
        self.collective = []
        self.spread = []

    def after_tick(self):
        world = self.body._world
        self.ticks += 1
        if self.target_tick is None and not np.array_equal(world.target, self.initial_target):
            self.target_tick = self.ticks
        if world.crashes > len(self.crashes):
            cause = "contact"
            if self.name == "raw_drone":
                x, y = world.pos
                causes = {"tilt": abs(world.tilt) > 1.3, "side": abs(x) > 2.2, "low": y < 0.05, "high": y > 3.2}
                cause = "+".join(k for k, hit in causes.items() if hit)
                if not cause:
                    raise ValueError("Unaccounted planar crash")
            self.crashes.append((self.ticks, cause))
        elif not self.down and np.linalg.norm(world.pos - world.target) < 0.4:
            self.near += 1
        self.down = world.down

    def send(self, u, case, delay):
        if case == "trim":
            u = self.matrix @ np.full(self.body.motors, trim(self.name))
        elif case == "expert":
            u = anchors._expert(self.body)
        elif case == "no_torque":
            u = self.matrix @ np.full(self.body.motors, (u @ self.matrix).mean())
        elif case in ("flip_one", *PLANAR_FLIPS):
            u = u.copy()
            if case != "flip_other":
                u[0] *= -1
            if case != "flip_one":
                u[1] *= -1
        elif case in ("expert_lift", "expert_torque"):
            ref = self.body._world.expert()["rotors"]
            mixed, clipped = substitute(u @ self.matrix, ref, case)
            u = self.matrix @ mixed
            self.clipped += clipped
        active = self.pending if delay else u
        self.pending = u.copy()
        if self.ticks < 20:
            rotors = active @ self.matrix
            self.collective.append(float(rotors.mean()))
            self.spread.append(float(rotors.std()))
        return self.body.step(active, ticks=2, on_tick=self.after_tick)

    def report(self, rewards):
        if self.body._wiring.faults or self.ticks != 2 * len(rewards):
            raise ValueError("A motor command or physics tick was lost")
        return {
            "reward": float(np.mean(rewards)),
            "early": float(np.mean(rewards[:50])),
            "late": float(np.mean(rewards[50:])) if len(rewards) > 50 else None,
            "near": self.near / self.ticks,
            "crashes": self.crashes,
            "first_s": (self.crashes[0][0] if self.crashes else self.ticks) * drone.DT,
            "signs": self.matrix.sum(0).astype(int).tolist(),  # Original cable before any flip.
            "motor_map": self.matrix.astype(int).tolist(),
            "first_target_tick": self.target_tick,
            "clipped": self.clipped / len(rewards),
            "initial_mean": float(np.mean(self.collective)),
            "initial_spread": float(np.mean(self.spread)),
            "reached": getattr(self.body._world, "reached", None),
        }


def measure(name, case, delay, net=None, *, seeds=STARTS, cycles=CYCLES):
    """Follow the full-rate driver and native cable. Only test conditions change commands."""
    seeds = tuple(seeds)
    if name not in BODIES or delay not in (0, 40) or not seeds or cycles < 1 or len(set(seeds)) != len(seeds):
        raise ValueError("Invalid body, delay or visit length")
    if case not in (*REFERENCES, *TREATMENTS[name], "direct") or (net is None) != (case in REFERENCES):
        raise ValueError("Expected weights exactly for direct and intervention cases")
    visits = [Visit(name, seed) for seed in seeds]
    n = len(visits)
    body = visits[0].body
    zero = np.zeros((n, body.motors))
    always = np.ones(n, dtype=bool)
    feedback = np.zeros(n)
    tape = np.empty((cycles * 2, n))
    if net is not None:
        driver = Rhythm(net, len(body.observation), body.motors, seeds, score_intervals=cycles)

    def readings():
        return np.stack([v.body.observation for v in visits])

    def move(commands):
        return [v.send(u, case, delay) for v, u in zip(visits, commands, strict=True)]

    for t in range(0, len(tape), 2):
        tape[t] = move(zero if net is None else driver.start(readings(), feedback, requests=always))
        tape[t + 1] = move(zero if net is None else driver.middle(readings(), tape[t]))
        if net is not None:
            _, feedback = driver.complete(tape[t + 1])
    return [v.report(rewards) for v, rewards in zip(visits, tape.T, strict=True)]


def summary(rows):
    return {
        "reward": float(np.mean([r["reward"] for r in rows])),
        "clear": sum(not r["crashes"] for r in rows),
        "events": sum(len(r["crashes"]) for r in rows),
        "reached": sum(r["reached"] for r in rows) if rows[0]["reached"] is not None else None,
    }


def main():
    models = {k: live_files.load(k, cohort.FOLDER) for k in MODELS[:-1]}
    models["persistent"] = demo_training.model("persistent")
    for name in BODIES:
        treatments = TREATMENTS[name]
        for delay in (0, 40):
            for label in (*REFERENCES, *MODELS, *treatments):
                case = "direct" if label in MODELS else label
                model = "persistent" if label in treatments else label
                rows = measure(name, case, delay, models.get(model))
                data = {
                    "body": name,
                    "delay": delay,
                    "label": label,
                    "seeds": STARTS,
                    "summary": summary(rows),
                    "rows": rows,
                }
                print(json.dumps(data, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
