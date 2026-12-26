"""Hidden, persistent changes to the readings in generated training lives."""

from math import isfinite
from operator import index

import torch

from . import pulse
from .cold_lesson import ColdLesson
from .range_lesson import RangeLesson
from .rotor_lesson import RotorLesson
from .station_lesson import StationLesson
from .thrust_world import ThrustWorld


class _Readings:
    def sense(self, x, t):
        after = x.gather(1, self._swap) if self._swap is not None else x * self._scale
        return torch.where(self._switch_at <= t, after, x)

    def observe(self, state, t=0, *, clean=False):
        return self.sense(super().observe(state, t, clean=clean), t)


# Keep all physical draws and the wiring on the same instance so that
# pulse.replicate copies both and observe always reads from the replica.
class _Practice(_Readings, pulse.Practice):
    pass


class _Mechanism(_Readings, pulse.Mechanism):
    pass


class _Arm(_Readings, pulse.LinkWorld):
    pass


class _Flight(_Readings, pulse.Rig):
    pass


class _Thrust(_Readings, ThrustWorld):
    pass


class _Rotor(_Readings, RotorLesson):
    pass


class _Ranges(_Readings, RangeLesson):
    pass


class _Station(_Readings, StationLesson):
    pass


class _Cold(_Readings, ColdLesson):
    pass


_WRAPPERS = {
    ColdLesson: _Cold,
    pulse.Practice: _Practice,
    pulse.Mechanism: _Mechanism,
    pulse.LinkWorld: _Arm,
    pulse.Rig: _Flight,
    ThrustWorld: _Thrust,
    RotorLesson: _Rotor,
    RangeLesson: _Ranges,
    StationLesson: _Station,
}


def apply_sensor(env, kind="swap", *, gain=0.25, at=None, steps=None, paired=False, generator=None):
    """Change readings starting with zero-based observation `at`, before its command.

    swap exchanges two random sensors (identity with one), reverse negates
    one, gain scales one and steady leaves all readings intact. With paired=True
    the second half contains unchanged physical twins. Use steps to exclude
    lookahead from the default middle-half boundary draw.
    """
    cls = _WRAPPERS.get(type(env))
    if cls is None or kind not in ("swap", "reverse", "gain", "steady"):
        raise ValueError("Expected a fresh pulse environment and a known sensor lesson")
    if not isfinite(gain) or gain < 0:
        raise ValueError("Expected a finite nonnegative sensor gain")
    steps = len(env.commands) if steps is None else index(steps)
    if not 2 <= steps <= len(env.commands) or (at is not None and not 0 < index(at) < steps):
        raise ValueError("The change must leave time for both phases of the training life")

    result = cls.__new__(cls)
    vars(result).update(vars(pulse.replicate(env, 2) if paired else env))
    batch, device = len(env.u), env.u.device
    sensors = env.order.shape[1] if isinstance(env, pulse.Rig) else env.sensors
    # Match clocks, affected ports and subsequent random draws across treatments.
    draws = torch.rand(batch, sensors + 1, device=device, generator=generator)
    margin = max(1, steps // 4)
    clock = margin + (draws[:, :1] * (steps - 2 * margin + 1)).floor().long()
    if at is not None:
        clock = torch.full_like(clock, at)
    result._switch_at = pulse.copies(clock, 2 if paired else 1)
    pair = draws[:, 1:].argsort(1)[:, :2]
    ports = torch.arange(sensors, device=device).expand(batch, -1)
    result._swap = None
    if kind == "swap":
        swap = ports.scatter(1, pair, pair.flip(1))
        result._swap = torch.cat((swap, ports)) if paired else swap
    else:
        factor = {"reverse": -1.0, "gain": gain, "steady": 1.0}[kind]
        scale = torch.where(ports == pair[:, :1], factor, 1.0)
        result._scale = torch.cat((scale, torch.ones_like(scale))) if paired else scale
    return result
