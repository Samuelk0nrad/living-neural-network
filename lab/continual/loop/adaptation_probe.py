"""Development only. Change actuator strength or drag inside a paired visit."""

import argparse
import json
from copy import deepcopy
from types import MethodType

import numpy as np

from ...worlds import drone, tracker
from .. import motion_check
from . import cohort, demo_training, live_files, policy
from .compute import move
from .drone_probe import cable
from .rhythm import Rhythm

STARTS = tuple(range(2211000, 2211008))
FOLLOW_UP = tuple(range(2211008, 2211040))
BODIES = ("raw_drone", "rover", "tracker")
MODELS = ("r12-long-changing", "r12-flight-long", "persistent")
SECOND = 25  # 40 ms commands, each covering two 20 ms physics ticks
BLOCK = 2 * SECOND  # 0–2 s baseline, 2–4 s exposure, 4–6 s follow-up


def _weak_rotor(world, actions, rotor=0):
    # The native law is F = ROTOR_MAX * (u + 1) / 2. Change F, after the cable.
    u = actions["rotors"].copy()
    u[rotor] = 0.75 * (u[rotor] + 1) - 1
    return drone.Drone.step(world, {"rotors": u})


def _weak_right(world, actions):
    return _weak_rotor(world, actions, rotor=1)


def _viscous(world, actions):
    # Inside the native tick, a = 6 * thrust - 2 * velocity. Add -4 * velocity.
    return tracker.Tracker._thrust(world, actions) - (4 / 6) * world.vel


def _switch(body, name, changed, rotor=0):
    """Toggle one instance between the two laws, preserving position and velocity."""
    if name == "rover":
        # Exactly invertible. Called only on a transition between conditions.
        body._gain[0] *= 0.5 if changed else 2.0
    elif name == "raw_drone":
        world = body._world
        step = _weak_right if rotor else _weak_rotor
        world.step = MethodType(step if changed else drone.Drone.step, world)
    elif name == "tracker":
        world = body._world
        world._thrust = MethodType(_viscous if changed else tracker.Tracker._thrust, world)
    else:
        raise ValueError("Unknown physical intervention")


class _Visit:
    def __init__(self, net, name, seeds, rotor):
        self.name = name
        self.rotor = rotor
        self.bodies = [motion_check.body(name, s) for s in seeds]
        b = self.bodies[0]
        self.driver = Rhythm(net, len(b.observation), b.motors, seeds, score_intervals=3 * BLOCK // 2)
        self.feedback = np.zeros(len(seeds))
        self.changed = False

    def physics(self, changed):
        if changed != self.changed:
            for body in self.bodies:
                _switch(body, self.name, changed, self.rotor)
            self.changed = changed

    def fork(self, changed, state):
        net = self.driver.agent.net
        branch = deepcopy(self, {id(net): net})
        branch.physics(changed)
        # Keep the recipient's last packet, reward, action, motor noise stream and clock.
        branch.driver.agent.h[:] = state
        return branch

    def readings(self):
        return np.stack([b.observation for b in self.bodies])

    def crashes(self):
        return np.array([b.crashes for b in self.bodies])

    def run(self):
        """One two-second block of full-rate direct driving at zero transport delay."""
        always = np.ones(len(self.bodies), bool)
        commands, rewards, readings = [], [], []
        for _ in range(BLOCK // 2):
            x = self.readings()
            first = self.driver.start(x, self.feedback, requests=always)
            early = move(self.bodies, first, 2)
            y = self.readings()
            second = self.driver.middle(y, early)
            late = move(self.bodies, second, 2)
            _, self.feedback = self.driver.complete(late)
            commands.extend((first, second))
            rewards.extend((early, late))
            readings.extend((x, y))
        return np.stack(commands), np.stack(rewards), np.stack(readings)


def measure(net: policy.Weights, name: str, seeds=STARTS, *, rotor=0):
    """Return per-start traces. Crossed axes after start are pose source, physics, h donor, time.

    Each binary axis uses 0 for nominal and 1 for shifted. The three ordinary
    traces include the identical prefix. The crossed continuations start at 4 s.
    Use rotor=1 to mirror the drone intervention onto the physical right rotor.
    """
    seeds = tuple(seeds)
    if name not in BODIES or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct development seeds and a supported body")
    if rotor not in (0, 1) or (rotor and name != "raw_drone"):
        raise ValueError("Only the raw drone has a mirrored rotor condition")
    twins = [_Visit(net, name, seeds, rotor) for _ in range(2)]
    base, changed = twins
    prefix = base.run()
    for a, b in zip(prefix, changed.run(), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(base.readings(), changed.readings())
    np.testing.assert_array_equal(base.driver.agent.h, changed.driver.agent.h)
    initial = base.crashes()
    np.testing.assert_array_equal(initial, changed.crashes())
    down = [getattr(getattr(b, "_world", None), "down", 0) > 0 for b in base.bodies]

    changed.physics(True)
    replay = deepcopy(changed.bodies)
    exposure = [v.run() for v in twins]
    # The event cannot affect any command until the first new packet arrives.
    np.testing.assert_array_equal(exposure[0][0][0], exposure[1][0][0])
    crossed = np.empty((len(seeds), 2, 2, 2, BLOCK))
    first = np.empty((len(seeds), 2, 2, base.bodies[0].motors))
    for source, visit in enumerate(twins):
        for physics in (0, 1):
            for donor, other in enumerate(twins):
                branch = visit.fork(bool(physics), other.driver.agent.h)
                commands, rewards, _ = branch.run()
                crossed[:, source, physics, donor] = rewards.T
                # The first command can depend on h but cannot yet see test physics.
                if physics == 0:
                    first[:, source, donor] = commands[0]
                else:
                    np.testing.assert_array_equal(first[:, source, donor], commands[0])
    extra = {}
    if name == "raw_drone":
        # Decode for reporting only. Compare the two histories at the same airframe pose.
        matrix = np.stack([cable(b) for b in base.bodies])
        extra["rotor_change"] = (first[:, :, 1] - first[:, :, 0]) @ matrix
        extra["airborne"] = np.array([[b._world.down == 0 for b in v.bodies] for v in twins]).T
    last = [v.run() for v in twins]
    for i, block in enumerate(last):
        np.testing.assert_array_equal(crossed[:, i, i, i], block[1].T)

    tape = np.concatenate([exposure[0][0], last[0][0]])
    replayed = np.stack([move(replay, command, 2) for command in tape])
    np.testing.assert_array_equal(replayed[0], exposure[1][1][0])
    if name != "rover" and any(b._wiring.faults for b in (*base.bodies, *changed.bodies, *replay)):
        raise ValueError("Unexpected wiring fault")
    crashes = np.stack([base.crashes(), changed.crashes(), [b.crashes for b in replay]], axis=1)
    return {
        "seeds": np.asarray(seeds),
        "nominal": np.concatenate([prefix[1], exposure[0][1], last[0][1]]).T,
        "changed": np.concatenate([prefix[1], exposure[1][1], last[1][1]]).T,
        "replay": np.concatenate([prefix[1], replayed]).T,
        "crossed": crossed,
        "crashes": crashes - initial[:, None],
        "down_at_event": np.asarray(down),
        **extra,
    }


def contrasts(data):
    """Average over physical starting states before counting paired starts."""
    delta = data["changed"] - data["nominal"]
    feedback = data["changed"] - data["replay"]
    x = data["crossed"].mean(axis=(1, 4))
    # Matched minus mismatched h, averaged equally over test physics.
    match = (x[:, 1, 1] - x[:, 1, 0] + x[:, 0, 0] - x[:, 0, 1]) / 2
    return {
        "nominal": data["nominal"][:, BLOCK:].mean(1),
        "changed": data["changed"][:, BLOCK:].mean(1),
        "first_changed": data["changed"][:, BLOCK : BLOCK + SECOND].mean(1),
        "last_changed": data["changed"][:, -SECOND:].mean(1),
        "delta": delta[:, BLOCK:].mean(1),
        "first": delta[:, BLOCK : BLOCK + SECOND].mean(1),
        "last": delta[:, -SECOND:].mean(1),
        "feedback": feedback[:, BLOCK:].mean(1),
        "match": match,
        "match_shifted": x[:, 1, 1] - x[:, 1, 0],
        "match_nominal": x[:, 0, 0] - x[:, 0, 1],
    }


def summary(data):
    effects = contrasts(data)
    return {
        **{k: float(v.mean()) for k, v in effects.items()},
        "wins": {k: int((effects[k] > 0).sum()) for k in ("delta", "feedback", "match")},
        "crashes": data["crashes"].sum(0).tolist(),
        "down_at_event": int(data["down_at_event"].sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow-up", action="store_true", help="Use 32 additional development starts")
    parser.add_argument("--mirror", action="store_true", help="Only the drone, weakening the right rotor")
    args = parser.parse_args()
    seeds = FOLLOW_UP if args.follow_up else STARTS
    for key in MODELS:
        net = demo_training.model(key) if key == "persistent" else live_files.load(key, cohort.FOLDER)
        for name in ("raw_drone",) if args.mirror else BODIES:
            result = measure(net, name, seeds, rotor=int(args.mirror))
            row = {"model": key, "body": name, "seeds": seeds, "summary": summary(result)}
            row["by_start"] = {k: v.tolist() for k, v in contrasts(result).items()}
            if name == "raw_drone":
                row["rotor"] = "right" if args.mirror else "left"
                for k in ("down_at_event", "crashes", "rotor_change", "airborne"):
                    row["by_start"][k] = result[k].tolist()
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
