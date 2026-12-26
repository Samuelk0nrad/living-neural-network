"""Development only. Cross a visible goal jump with one hidden motor change at 10 s."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from ...worlds.base import DT
from .. import motion_check
from ..rover import Rover
from . import archive, cohort, live_files, policy
from .rhythm import Rhythm

STARTS = tuple(range(2221000, 2221064))
SIZES = {"r12-long-changing": 64, "r12-flight-long": 24}
LIMITS = {"rover": (0.45, 1.15), "polar": (0.23, 0.90)}
SECOND = 25  # two 20 ms ticks per command
HALF = 10 * SECOND
EXPOSE = 2 * SECOND
HOLD = 0.10
STRENGTHS = (-1.0, 0.5)
equal = np.testing.assert_array_equal


def _target(body):
    return body._target if isinstance(body, Rover) else body.target


def _position(body):
    return body._position if isinstance(body, Rover) else body.hand


def replacement(name, seed, old):
    """Sample from native support independently of event pose, policy and wire."""
    rng = np.random.default_rng([seed, 2221090, tuple(LIMITS).index(name)])
    radius = np.linalg.norm(old)
    for _ in range(10000):
        a = rng.uniform(-np.pi, np.pi)
        r = rng.uniform(*LIMITS[name])
        new = r * np.array([np.cos(a), np.sin(a)])
        if abs(old @ new) > 0.5 * radius * r:  # bearing change outside 60–120 degrees
            continue
        if name == "polar" and abs(r - radius) < 0.15:
            continue
        if 0.55 <= np.linalg.norm(new - old) <= 1.10:
            return new
    raise ValueError("No replacement target")


def _set_goals(bodies, goals):
    for body, goal in zip(bodies, goals, strict=True):
        before = body.observation.copy()
        delta = goal - _target(body)
        if isinstance(body, Rover):
            expected = delta
        else:
            expected = np.r_[delta, 0.0, 0.0][body._read_order] * body._read_sign
        _target(body)[:] = goal
        np.testing.assert_allclose(body.observation - before, expected, atol=1e-14, rtol=0)


def _apply(commands, wire, strength):
    """Change the physical signal after inference. Keep the issued command in memory."""
    actual = commands.copy()
    if wire is not None:
        actual[..., wire] *= strength
    return actual


class _Visit:
    def __init__(self, net, name, seeds, strength):
        self.bodies = [motion_check.body(name, s) for s in seeds]
        self.driver = Rhythm(net, len(self.bodies[0].observation), 2, seeds, score_intervals=HALF)
        self.feedback = np.zeros(len(seeds))
        self.requests = np.ones(len(seeds), bool)
        self.strength = strength

    def fork(self):
        net = self.driver.agent.net
        return deepcopy(self, {id(net): net})

    def read(self):
        return np.stack([body.observation for body in self.bodies])

    def run(self, n, wire=None, *, trace=False):
        size = len(self.bodies)
        commands = np.empty((n, size, 2), np.float32)
        rewards = np.empty((n, size))
        positions = np.empty((2 * n, size, 2)) if trace else None

        def send(t, u):
            commands[t] = u
            applied = _apply(u, wire, self.strength)
            for i, (body, action) in enumerate(zip(self.bodies, applied, strict=True)):
                points = []
                record = (lambda points=points, body=body: points.append(_position(body).copy())) if trace else None
                rewards[t, i] = body.step(action, ticks=2, on_tick=record)
                if trace:
                    positions[2 * t : 2 * t + 2, i] = points
            return rewards[t]

        for t in range(0, n, 2):
            u = self.driver.start(self.read(), self.feedback, requests=self.requests)
            early = send(t, u)
            v = self.driver.middle(self.read(), early)
            _, self.feedback = self.driver.complete(send(t + 1, v))
        if trace:
            goals = np.stack([_target(b) for b in self.bodies])
            distance = np.linalg.norm(positions - goals, axis=-1)
            check = (1 - 2 * np.tanh(distance / 0.4)).reshape(n, 2, size).mean(axis=1)
            np.testing.assert_allclose(rewards, check, atol=2e-15, rtol=0)
        return commands, rewards, positions


def _replay(event, commands, wire=None):
    bodies = deepcopy(event.bodies)
    actual = _apply(commands, wire, event.strength)
    return np.array([[b.step(u, ticks=2) for b, u in zip(bodies, row, strict=True)] for row in actual])


def _cross(ordinary, altered, wire, live):
    """Replay 12–14 s with only h transplanted. Axes are pose, future wire, donor, start."""
    result = np.empty((2, 2, 2, len(ordinary.bodies)))
    twins = (ordinary, altered)
    for source, visit in enumerate(twins):
        for donor, history in enumerate(twins):
            for changed, future in enumerate((None, wire)):
                branch = visit.fork()
                branch.driver.agent.h[:] = history.driver.agent.h
                u, r, _ = branch.run(EXPOSE, future)
                result[source, changed, donor] = r.mean(0)
                if changed == 0:
                    first = u[0]
                else:
                    equal(first, u[0])
                if source == changed == donor:
                    actual = live[wire + 1 if changed else 0]
                    equal(u, actual[0][EXPOSE : 2 * EXPOSE])
                    equal(r, actual[1][EXPOSE : 2 * EXPOSE])
    return result


def _check_physics(event, order, live):
    """Verify one example of each motor order directly on native signs or gains."""
    for left_wire in np.unique(order[:, 0]):
        i = np.flatnonzero(order[:, 0] == left_wire)[0]
        for physical, wire in enumerate(order[i]):
            body = deepcopy(event.bodies[i])
            if event.strength == -1:
                signs = body._polarity if isinstance(body, Rover) else body._motor_sign
                signs[physical] *= -1
            else:
                body._gain[physical] *= event.strength
            commands, rewards, xy = live[wire + 1]
            scores = [body.step(u, ticks=2) for u in commands[:, i]]
            equal(scores, rewards[:, i])
            equal(_position(body), xy[-1, i])


def _seconds(values):
    return values.reshape(*values.shape[:-2], 10, SECOND, values.shape[-1]).mean(-2)


def _condition(event, goal, order):
    _set_goals(event.bodies, goal)
    states, live = [], []
    for wire in (None, 0, 1):
        visit = event.fork()
        first = visit.run(EXPOSE, wire, trace=True)
        states.append(visit.fork())
        last = visit.run(HALF - EXPOSE, wire, trace=True)
        live.append(tuple(np.concatenate(pair) for pair in zip(first, last, strict=True)))
        equal(live[0][0][0], live[-1][0][0])
    _check_physics(event, order, live)
    replay, crossed = [], []
    for wire in (0, 1):
        replay.append(_replay(event, live[0][0], wire))
        equal(replay[-1][0], live[wire + 1][1][0])
        crossed.append(_cross(states[0], states[wire + 1], wire, live))
    zero = _replay(event, np.zeros_like(live[0][0]))
    distance = np.linalg.norm(np.stack([v[2] for v in live]) - goal, axis=-1)
    return {
        "reward": _seconds(np.stack([v[1] for v in live])),
        "replay": _seconds(np.stack(replay)),
        "zero": _seconds(zero),
        "inside": distance <= HOLD,
        "crossed": np.stack(crossed),
    }


def measure(net: policy.Weights, name, seeds=STARTS, *, strength=-1.0):
    """Keep per-start rewards by second and hold indicators by physics tick.

    Live axes are fixed/moved, unchanged/wire 0/wire 1, time, start.
    Crossed axes are goal, wire, pose source, future setting, memory source, start.
    """
    seeds = tuple(seeds)
    if name not in LIMITS or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct development seeds and a supported body")
    if strength not in STRENGTHS or 2 * DT * SECOND != 1:
        raise ValueError("Expected a single reversal or half gain with 20 ms physics ticks")
    prefix = _Visit(net, name, seeds, strength)
    old = np.stack([_target(b) for b in prefix.bodies])
    new = np.stack([replacement(name, seed, t) for seed, t in zip(seeds, old, strict=True)])
    goals = np.stack([old, new])
    order = np.stack([b._order if name == "rover" else b._motor_order for b in prefix.bodies])
    equal(np.sort(order, axis=1), np.tile([0, 1], (len(seeds), 1)))
    commands, _, xy = prefix.run(HALF, trace=True)
    pre = xy[-2 * SECOND :]
    data = {
        "body": name,
        "strength": strength,
        "seeds": seeds,
        "goals": goals,
        "physical_to_wire": order,
        "switch_xy": xy[-1],
        "pre_held": (np.linalg.norm(pre - old, axis=-1) <= HOLD).all(0),
        "pre_travel": np.linalg.norm(np.diff(xy[-2 * SECOND - 1 :], axis=0), axis=-1).sum(0),
    }
    if name == "rover":
        # The axle can stay still while both wheels turn. Recover actual wheel speeds.
        speeds = []
        for i, seed in enumerate(seeds):
            body = Rover(seed)
            trace = []
            for u in commands[:, i]:
                body.step(u, ticks=2, on_tick=lambda trace=trace, body=body: trace.append(body._speed.copy()))
            equal(body._position, xy[-1, i])
            speeds.append(trace[-2 * SECOND :])
        data["mean_speed"] = np.abs(speeds).mean(1)
        data["peak_speed"] = np.abs(speeds).max(1)
    rows = [_condition(prefix.fork(), goal, order) for goal in goals]
    data.update({k: np.stack([row[k] for row in rows]) for k in rows[0]})
    for key in ("reward", "replay", "zero", "crossed"):
        if not (np.abs(data[key]) <= 1).all():
            raise ValueError("Invalid reward")
    return data


def first_hold(inside):
    """Seconds to completion of a sliding one-second hold, infinity for censored starts."""
    width = 2 * SECOND
    missed = (~inside).cumsum(axis=-2)
    missed = np.concatenate((np.zeros_like(missed[..., :1, :]), missed), axis=-2)
    complete = missed[..., width:, :] == missed[..., :-width, :]
    return np.where(complete.any(-2), (complete.argmax(-2) + width) * DT, np.inf)


def _holds(inside):
    times = first_hold(inside)
    both = times[1:].max(0)
    final = inside[:, -2 * SECOND :].all(1)
    medians = np.median(times, axis=1)
    return {
        "median_first_held_s": [float(x) if np.isfinite(x) else None for x in medians],
        "both_by_4s": int((both <= 4).sum()),
        "both_by_10s": int((both <= 10).sum()),
        "final_held_by_wire": final.sum(1).tolist(),
        "held_both_wires": int(final[1:].all(0).sum()),
    }


def _parked(data):
    held = data["pre_held"]
    subsets = {"held": held, "low_travel": held & (data["pre_travel"] <= 0.05)}
    if "mean_speed" in data:
        for key in ("mean_speed", "peak_speed"):
            subsets[key] = held & (data[key].max(1) <= 0.05)
    result = {}
    for key, mask in subsets.items():
        means = data["zero"].mean(1)[:, mask]
        result[key] = {
            "count": int(mask.sum()),
            "zero_fixed_moved": means.mean(1).tolist() if mask.any() else None,
            "positive_fixed_negative_moved": int(((means[0] > 0) & (means[1] < 0)).sum()),
        }
    return result


def summary(data):
    """Pair within start before resampling. Training fits are never resampled."""
    n = len(data["seeds"])
    draws = np.random.default_rng(2221099).integers(n, size=(10000, n))

    def estimate(a):
        ci = np.quantile(a[draws].mean(1), [0.025, 0.975]).tolist() if n > 1 else None
        return {"mean": float(a.mean()), "ci": ci}

    reward = data["reward"]
    altered = reward[:, 1:].mean(1)
    gap = altered - reward[:, 0]
    # Average equally over wire identities and physical histories before pairing donors.
    crossed = data["crossed"].mean(axis=(1, 2))
    match_altered = crossed[:, 1, 1] - crossed[:, 1, 0]
    match_nominal = crossed[:, 0, 0] - crossed[:, 0, 1]
    match = (match_nominal + match_altered) / 2
    result = {
        "body": str(data["body"]),
        "strength": float(data["strength"]),
        "starts": n,
        "interaction": estimate((gap[1] - gap[0]).mean(0)),
        "match_change": estimate(match[1] - match[0]),
        "parked": _parked(data),
    }
    for k, condition in enumerate(("fixed", "moved")):
        early = gap[k, :2].mean(0)
        late = gap[k, -2:].mean(0)
        result[condition] = {
            "nominal": float(reward[k, 0].mean()),
            "altered": float(altered[k].mean()),
            "gap": float(gap[k].mean()),
            "gap_early": float(early.mean()),
            "gap_late": estimate(late),
            "gap_late_minus_early": estimate(late - early),
            "replay": float(data["replay"][k].mean()),
            "zero": float(data["zero"][k].mean()),
            "match": estimate(match[k]),
            "match_altered": estimate(match_altered[k]),
            **_holds(data["inside"][k]),
        }
    return result


def _report(data):
    row = dict(model=str(data["model"]), checkpoint=str(data["checkpoint"]), **summary(data))
    print(json.dumps(row, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Live model keys or paths to recurrent checkpoint files")
    parser.add_argument("--body", choices=LIMITS)
    parser.add_argument("--starts", type=int, help="First N development starts (1–64)")
    parser.add_argument("--strength", type=float, choices=STRENGTHS, default=-1.0)
    parser.add_argument("--output", type=Path, help="Write compact per-start arrays to this directory")
    parser.add_argument("--summary", nargs="+", type=Path, help="Read probe archives without running visits")
    args = parser.parse_args()
    if args.summary:
        if args.models or args.output or args.starts is not None or args.body or args.strength != -1:
            parser.error("--summary only accepts probe archives")
        for path in args.summary:
            with np.load(path, allow_pickle=False) as data:
                _report(dict(data))
        return
    if args.starts is not None and not 1 <= args.starts <= len(STARTS):
        parser.error("--starts must be between 1 and 64")
    for key in args.models or SIZES:
        if key in live_files.SPECS:
            model = key
            net = live_files.load(key, cohort.FOLDER)
            digest = live_files.SPECS[key]["sha256"]
        else:
            path = Path(key)
            if not path.is_file():
                parser.error(f"Unknown model or checkpoint {key}")
            net, _ = policy.load(path)
            digest = archive.digest(path)
            # Training runs often use identical step filenames in different folders.
            model = f"{path.stem}-{digest[:12]}"
        seeds = STARTS[: args.starts or SIZES.get(key, len(STARTS))]
        for name in (args.body,) if args.body else LIMITS:
            data = dict(model=model, checkpoint=digest, **measure(net, name, seeds, strength=args.strength))
            if args.output:
                suffix = "" if args.strength == -1 else "-half"
                archive.output(args.output / f"{model}-{name}{suffix}.npz", **data)
            _report(data)


if __name__ == "__main__":
    main()
