"""One hidden, persistent wiring change per paired training visit."""

from functools import cache

import torch

from lab.continual.loop import pulse
from lab.continual.loop.actuator_lesson import _WRAPPERS

KINDS = ("reverse", "gain", "delay", "mixed", "steady")


@cache
def _wrapper(base):
    class Changed(base):
        stationary_steps = False

        def start(self):
            # One upstream packet per branch. The native queue remains in the physical state.
            return (*super().start(), self.u)

        def observe(self, state, t=0, *, clean=False):
            return super().observe(state[:-1], t, clean=clean)

        def transmit(self, u, t, previous):
            active = self._switch_at <= t
            signal = torch.where(self._extra_delay, previous, u * self._factor)
            return torch.where(active, signal, u)

        def step(self, state, u, t, *, wait=None):
            signal = self.transmit(u, t, state[-1])
            physical, reward = super().step(state[:-1], signal, t, wait=wait)
            return (*physical, u), reward

        if getattr(base, "stationary_steps", False):

            def query_batch(self, times):
                batch = pulse.replicate(self, len(times))
                batch._switch_at = torch.cat([self._switch_at - t for t in times])
                return batch

    return Changed


def apply_changes(env, kind="mixed", *, steps=None, at=None, generator=None):
    """Double a fresh half-batch into changed and unaffected twins.

    The first half gets a uniformly chosen nonempty proper subset of wires,
    uniform by size, with a singleton on a one-wire body. Mixed chooses one
    of sign reversal, a common gain from 0.25 to 0.75, or one extra packet of
    delay with equal probability. Steady retains the sham onset and scope.
    All kinds reserve exactly the same random draw as paired motor-steady.
    """
    if type(env) not in _WRAPPERS or kind not in KINDS:
        raise ValueError("Expected a fresh pulse world and a known motor change")
    steps = len(env.commands) if steps is None else steps
    if type(steps) is not int or not 2 <= steps <= len(env.commands):
        raise ValueError("Reserve both phases within the available tape")
    if at is not None and (type(at) is not int or not 0 < at < steps):
        raise ValueError("Choose an interior command index")

    n, motors = env.u.shape
    draws = torch.rand(n, motors + 2, device=env.u.device, generator=generator)
    margin = max(1, steps // 4)
    clock = margin + (draws[:, :1] * (steps - 2 * margin + 1)).floor().long()
    if at is not None:
        clock = torch.full_like(clock, at)

    # Partition one uniform into equal size bins, then three event bins.
    # Its remaining fraction supplies the gain. Keep the legacy RNG budget.
    block = draws[:, 1:2] * max(1, motors - 1)
    event = block.frac() * 3
    gain = 0.25 + 0.5 * event.frac()
    rank = draws[:, 2:].argsort(1).argsort(1)
    scope = rank <= block.floor()
    mode = event.floor() if kind == "mixed" else torch.full_like(event, KINDS.index(kind))
    factor = torch.where(mode == 0, -1.0, torch.where(mode == 1, gain, 1.0))

    cls = _wrapper(type(env))
    result = cls.__new__(cls)
    vars(result).update(vars(pulse.replicate(env, 2)))
    result._switch_at = clock.repeat(2, 1)
    result._scope = scope.repeat(2, 1)
    result._factor = torch.cat((torch.where(scope, factor, 1.0), torch.ones_like(env.u)))
    result._extra_delay = torch.cat((scope & (mode == 2), torch.zeros_like(scope)))
    return result
