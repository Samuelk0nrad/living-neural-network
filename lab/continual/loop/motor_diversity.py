"""Paired ordinary and mean-command visits on the public fixed-target 3D quad.

Print one JSON object per checkpoint, sensor count and delay. All times are
seconds from cold launch. Energy is pooled over scalar entries within each
window. A zero-energy signal has share zero. An unobserved window is null.
"""

import argparse
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean

import numpy as np

from lab.continual.loop import hover_check as hover
from lab.continual.loop import policy

HZ = hover.HZ // 2  # one fresh command per two simulator ticks
WINDOWS = ((0, 1), (1, 2), (2, 4))
FIELDS = ("reward_1s", "reward_5s", "reward", "first_s", "crashes", "clear_5s", "clear", "score")
SIGNALS = ("command", "state", "rotor")


def _energy(values, motor_axis):
    """One row per packet or life. Center within each motor group before reducing."""
    x = np.asarray(values, dtype=np.float64)
    mean = x.mean(axis=motor_axis, keepdims=True)
    axes = tuple(range(1, x.ndim))
    return np.stack(
        (
            np.square(x - mean).sum(axis=axes),
            np.square(mean).sum(axis=axes) * x.shape[motor_axis],
            np.square(x).sum(axis=axes),
            np.abs(x).sum(axis=axes),
            np.full(len(x), x[0].size),
        ),
        axis=1,
    )


def _metrics(totals):
    centered, common, total, absolute, count = map(float, totals)
    return {
        "centered_energy": centered,
        "common_energy": common,
        "total_energy": total,
        "share": centered / total if total else 0.0,
        "mean_abs": absolute / count,
        "count": int(count),
    }


@dataclass(frozen=True, kw_only=True)
class _Trace(policy.Weights):
    """Observe the ordinary recurrent cell and intervene before Stream.issue."""

    tied: bool
    commands: list = field(default_factory=list)
    states: list = field(default_factory=list)

    def advance(self, *args, **kwargs):
        h, out = super().advance(*args, **kwargs)
        if len(self.states) < WINDOWS[-1][1] * HZ:
            # h is [life, sensor, motor, feature]. Never center across sensors or lives.
            self.states.append(_energy(h, 2))
        return h, out

    def motor(self, out):
        u = super().motor(out)
        if self.tied:
            u = np.broadcast_to(u.mean(1, keepdims=True), u.shape).copy()
        self.commands.append(u.copy())
        return u


class _Launch(hover._Hover):
    """Keep the original cable and simulator even when withholding the range wires."""

    def __init__(self, seed, sensors):
        super().__init__(seed)
        self.rotors = []
        if len(self.observation) != 38 or self.motors != 4:
            raise RuntimeError("Unexpected public quad ports")
        if sensors == 12:
            # Keep gyro, level, flow and beacon in their original anonymous order.
            keep = self._order < 12
            self._observation = self._observation[keep]
            self._order = self._order[keep]

    def apply(self, command):
        reward = super().apply(command)
        # Read the actual delayed, clipped command. The remaining permutation
        # cancels from all three energies. This observation never enters the cell.
        sign = self._wiring.plugs["rotors"][2]
        self.rotors.append(self._wiring.last["rotors"] * sign)
        return reward


def _run(net, seeds, delay, seconds, sensors, tied):
    bodies = [_Launch(seed, sensors) for seed in seeds]
    trace = _Trace(**vars(net), tied=tied)
    steps = seconds * HZ
    hover._run(trace, bodies, seeds, delay, steps)
    if len(trace.commands) != steps or len(trace.states) != WINDOWS[-1][1] * HZ:
        raise RuntimeError("Unexpected public observer cadence")
    commands, states = np.stack(trace.commands), np.stack(trace.states)
    for i, body in enumerate(bodies):
        rewards = np.asarray(body.rewards)
        if body._wiring.faults or len(rewards) != steps or not np.isfinite(rewards).all():
            raise RuntimeError("Invalid quad visit")
        result = dict(
            crashes=body.crashes,
            reward=float(rewards.mean()),
            reward_1s=float(rewards[:HZ].mean()),
            reward_5s=float(rewards[: 5 * HZ].mean()),
            **hover._physical(body.before, steps * 2),
        )
        result.update({f"clear_{end}s": len(body.before) >= end * hover.HZ for _, end in WINDOWS})
        signals = {
            "command": _energy(commands[:, i], 1),
            "state": states[:, i],
            "rotor": _energy(body.rotors, 1),
        }
        # Number of entire 40 ms holds that ended strictly before first contact.
        yield result, signals, len(body.before) // 2


def _windows(signals, limit):
    rows = {}
    for start, end in WINDOWS:
        lo, hi = start * HZ, min(end * HZ, limit)
        rows[f"{start}-{end}"] = {k: _metrics(v[lo:hi].sum(0)) for k, v in signals.items()} if lo < hi else None
    return rows


def evaluate(controller, seeds, delay=0, *, seconds=5, sensors=38):
    """Return one pair per seed. The two arms have independent closed-loop histories.

    command measures issued anonymous values. rotor measures applied physical
    commands after the queue and signs. state measures the post-update hidden
    tensor. matched windows stop before either arm's first contact. The full
    windows and visit rewards retain all downtime and subsequent launches.
    """
    if type(delay) is not int or delay not in (0, 40):
        raise ValueError("Expected a 0 or 40 ms delay")
    if type(seconds) is not int or seconds not in (5, 20):
        raise ValueError("Expected a 5 or 20 second visit")
    if type(sensors) is not int or sensors not in (12, 38):
        raise ValueError("Expected 12 or 38 sensors")
    if hover.quad.DT != 1 / 50 or HZ != 25 or hover.quad.REACH_DISTANCE != 0.4:
        raise RuntimeError("The public quad timing or reach radius changed")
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
    seeds = tuple(map(int, seeds))
    if not isinstance(controller, policy.Weights):
        controller, _ = policy.load(controller)
    baseline = _run(controller, seeds, delay, seconds, sensors, tied=False)
    intervention = _run(controller, seeds, delay, seconds, sensors, tied=True)
    pairs = []
    for seed, (ordinary, left, n), (tied, right, m) in zip(seeds, baseline, intervention, strict=True):
        for result, signals in ((ordinary, left), (tied, right)):
            result["windows"] = _windows(signals, seconds * HZ)
            result["matched"] = _windows(signals, min(n, m))
        delta = {k: tied[k] - ordinary[k] for k in FIELDS}
        pairs.append({"seed": seed, "ordinary": ordinary, "tied": tied, "tied_minus_ordinary": delta})
    return pairs


def _pool(rows):
    if not rows:
        return None
    pooled = {}
    for name in SIGNALS:
        values = [r[name] for r in rows]
        totals = [sum(v[key] for v in values) for key in ("centered_energy", "common_energy", "total_energy")]
        absolute = sum(v["mean_abs"] * v["count"] for v in values)
        pooled[name] = _metrics((*totals, absolute, sum(v["count"] for v in values)))
    return dict(visits=len(rows), **pooled)


def summary(pairs):
    """Equal weight per visit for outcomes and pooled energy ratios for signals."""
    result = {"pairs": len(pairs)}
    for arm in ("ordinary", "tied", "tied_minus_ordinary"):
        rows = [p[arm] for p in pairs]
        values = {k: fmean(r[k] for r in rows) for k in FIELDS}
        if arm != "tied_minus_ordinary":
            for group in ("windows", "matched"):
                values[group] = {
                    w: _pool([r[group][w] for r in rows if r[group][w] is not None]) for w in rows[0][group]
                }
        result[arm] = values
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="+", help="Portable loop .npz checkpoint")
    parser.add_argument("--start", type=int, default=2330000)
    parser.add_argument("--n", type=int, default=1, help="Number of consecutive launch seeds")
    parser.add_argument("--seconds", type=int, choices=(5, 20), default=5)
    parser.add_argument("--delay", type=int, choices=(0, 40), nargs="+", default=(0, 40), help="Motor delay in ms")
    parser.add_argument("--sensors", type=int, choices=(38, 12), nargs="+", default=(38,), help="All 38 or motion 12")
    parser.add_argument("--summary-only", action="store_true", help="Omit per-seed records")
    args = parser.parse_args(argv)
    if args.start < 0 or args.n < 1:
        parser.error("Use a nonnegative --start and a positive --n")
    starts = range(args.start, args.start + args.n)
    for path in args.checkpoint:
        raw = path.read_bytes()
        net, _ = policy.load(io.BytesIO(raw))
        for sensors in args.sensors:
            for delay in args.delay:
                pairs = evaluate(net, starts, delay, seconds=args.seconds, sensors=sensors)
                record = {
                    "checkpoint": str(path),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "sensors": sensors,
                    "delay_ms": delay,
                    "seconds": args.seconds,
                    "start": args.start,
                    "summary": summary(pairs),
                }
                if not args.summary_only:
                    record["pairs"] = pairs
                print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
