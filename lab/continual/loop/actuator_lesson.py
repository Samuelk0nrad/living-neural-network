"""Hidden changes to the electrical signal in generated training lives."""

from operator import index

import torch

from . import pulse
from .cold_lesson import ColdLesson
from .range_lesson import RangeLesson
from .rotor_lesson import RotorLesson
from .station_lesson import StationLesson
from .thrust_world import ThrustWorld


class _Transmission:
    """Only new signals change. The simulator still owns the queue and all lag."""

    # A query after a switch cannot share the clock of the initial state.
    stationary_steps = False

    def transmit(self, u, t):
        changed = self._switch_at <= t
        if self._swap is not None:
            return torch.where(changed, u.gather(1, self._swap), u)
        return u * torch.where(changed, self._after, self._before)

    def step(self, state, u, t, *, wait=None):
        return super().step(state, self.transmit(u, t), t, wait=wait)


# Keep the simulator's fields directly on the instance. pulse.replicate can
# then copy every life, including this change, without any bound-method alias.
class _Practice(_Transmission, pulse.Practice):
    pass


class _Mechanism(_Transmission, pulse.Mechanism):
    pass


class _Arm(_Transmission, pulse.LinkWorld):
    pass


class _Flight(_Transmission, pulse.Rig):
    pass


class _Thrust(_Transmission, ThrustWorld):
    pass


class _Rotor(_Transmission, RotorLesson):
    pass


class _Ranges(_Transmission, RangeLesson):
    pass


class _Station(_Transmission, StationLesson):
    pass


class _Cold(_Transmission, ColdLesson):
    def query_batch(self, times):
        """Translate just the hidden transmission clock for each cloned state."""
        batch = pulse.replicate(self, len(times))
        batch._switch_at = torch.cat([self._switch_at - t for t in times])
        return batch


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


def apply_strength(
    env, kind="strength", *, scope="single", low=0.25, high=1.0, at=None, steps=None, paired=False, generator=None
):
    """Return a training world with a hidden change at a zero-based command index.

    By default sample a boundary in the middle half of each life. Pass steps to
    exclude extra commands reserved for lookahead. Give every alternative the
    same generator state to match clocks, scopes and subsequent random draws.

    strength goes from high to low, reverse changes polarity and steady is
    unchanged. Scope selects one random port, all ports or a 50/50 mixture.
    swap exchanges two random ports regardless of scope (identity with one).

    balanced uses low then high and the opposite order in equal halves of
    the batch. fixed holds those starting gains throughout. All cases match
    clocks and affected ports across halves, with one extra first-half row
    in an odd batch. paired=True doubles the batch, making the two halves
    exact physical twins. For strength, reverse and swap the second twin
    retains its initial wiring and gain throughout.
    """
    cls = _WRAPPERS.get(type(env))
    if cls is None or kind not in ("strength", "balanced", "fixed", "reverse", "swap", "steady"):
        raise ValueError("Expected a fresh pulse environment and a known actuator lesson")
    if scope not in ("single", "all", "mixed") or not 0 <= low < high <= 1:
        raise ValueError("Expected single, all or mixed scope and 0 <= low < high <= 1")
    steps = len(env.commands) if steps is None else index(steps)
    if not 2 <= steps <= len(env.commands) or (at is not None and not 0 < index(at) < steps):
        raise ValueError("The change must leave time for both phases of the training life")

    result = cls.__new__(cls)
    vars(result).update(vars(pulse.replicate(env, 2) if paired else env))
    batch, motors = result.u.shape
    device = result.u.device
    half = (batch + 1) // 2
    # One draw of the same size for every treatment. No random calls on a
    # branch, and no time-major fields for pulse.replicate to special-case.
    draws = torch.rand(half, motors + 2, device=device, generator=generator)
    draws = torch.cat((draws, draws[: batch - half]))
    margin = max(1, steps // 4)
    clock = margin + (draws[:, :1] * (steps - 2 * margin + 1)).floor().long()
    result._switch_at = clock if at is None else torch.full_like(clock, at)
    order = draws[:, 2:].argsort(1)
    ports = torch.arange(motors, device=device)
    first = torch.arange(batch, device=device)[:, None] < half
    selected = ports == order[:, :1]
    if scope == "all":
        selected = torch.ones_like(selected)
    elif scope == "mixed":
        selected = selected | (draws[:, 1:2] < 0.5)

    result._swap = None
    if kind == "swap":
        pair = order[:, :2]
        swap = ports.expand_as(order).scatter(1, pair, pair.flip(1))
        result._swap = torch.where(first, swap, ports) if paired else swap
    else:
        if kind in ("balanced", "fixed"):
            before = torch.where(first, low, high)
            after = before if kind == "fixed" else torch.where(first, high, low)
        else:
            before = high if kind == "strength" else 1.0
            after = {"strength": low, "reverse": -1.0, "steady": 1.0}[kind]
            if paired:
                after = torch.where(first, after, before)
        result._before = torch.where(selected, before, 1.0)
        result._after = torch.where(selected, after, 1.0)
    return result
