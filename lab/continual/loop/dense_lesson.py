"""Optional extra anonymous readings for differentiable pulse training worlds."""

from functools import cache
from math import tau

import torch

from . import pulse


def planar_ranges(position, angle, region, bearing):
    """Proximity in the rig's random box. Positive tilt turns up towards +x."""
    radius, reach = 0.2, 4.0
    heading = angle + bearing
    direction = torch.stack((heading.sin(), heading.cos()), -1)
    # Rig reports the final substep even after a hit. Project overshoot
    # to contact. Walls lie one body radius beyond the centre limits.
    center = position.clamp(-region, region)
    gap = region[:, None] - center[:, None] * direction.sign() + radius
    # Smaller components cannot see that face within reach, even in
    # contact. Bound the quotient before taking the nearer intersection.
    speed = direction.abs().clamp_min(radius / (reach + radius))
    distance = (gap / speed).amin(-1) - radius
    return 1 - (distance / reach).clamp(0, 1)


@cache
def _wrapper(base):
    # All tensors stay directly on the instance, with leading life axes for
    # pulse.replicate. The parent may itself be an actuator or sensor lesson.
    class Dense(base):
        def start(self):
            return (*super().start(), torch.zeros_like(self._rate_echo))

        def step(self, state, u, t, *, wait=None):
            physical, reward = super().step(state[:-1], u, t, wait=wait)
            # The echo follows the issued command, never the hidden actuator.
            # Keep it in the branch state so private queries cannot advance it.
            echo = torch.lerp(state[-1], u.gather(1, self._port_echo), self._rate_echo)
            return (*physical, echo), reward

        def observe(self, state, t=0, *, clean=False):
            raw = super().observe(state[:-1], t, clean=clean)
            x = torch.cat((raw, self._foreign[:, t], state[-1], self._constant, self._sine[:, t]), dim=1)
            if self._bearing is not None:
                ranges = planar_ranges(state[0], state[2], self.region, self._bearing)
                x = torch.cat((x, ranges * self._ray_gain), dim=1)
            return x.gather(1, self._dense_order) * self._dense_sign

    return Dense


def validate_readings(counts, batch, paired):
    if (
        not isinstance(counts, tuple)
        or len(counts) not in (3, 4, 5)
        or any(type(n) is not int or n < 0 for n in counts)
    ):
        raise ValueError("Provide counts for trajectories, echoes, constants and optional sines and planar rays")
    if len(counts) == 5 and counts[4] not in (0, 4, 12, 26):
        raise ValueError("Use 0, 4, 12 or 26 planar rays")
    if type(paired) is not bool or paired and batch % 2:
        raise ValueError("Paired lives require two equal halves")
    if counts[0] and batch < (4 if paired else 2):
        raise ValueError("Foreign trajectories require at least two distinct bodies")


@torch.no_grad()
def apply_dense(env, counts=(0, 0, 0), *, generator=None, paired=False):
    """Wrap a fresh pulse world after any paired events, before packing.

    counts gives (other-body trajectories, low-pass motor echoes, constants[, sines[, flight rays]]).
    Zero disables the wrapper exactly. Otherwise pass a separate device-local
    generator, registered before capture if using a CUDA graph. Pass paired=True
    for changed/steady twins in two halves. Their extra wiring and donor tapes
    match, but each twin's own commands drive its echoes.
    """
    batch, motors = env.u.shape
    validate_readings(counts, batch, paired)
    if not isinstance(env, pulse.Rig):
        counts = counts[:4]
    if not any(counts):
        return env
    if generator is None or hasattr(env, "_dense_order"):
        raise ValueError("Provide a separate generator and apply extra readings only once")

    trajectories, echoes, constants = counts[:3]
    oscillators = counts[3] if len(counts) >= 4 else 0
    copies = 2 if paired else 1
    n = batch // copies
    device = env.u.device
    source = env if not paired else pulse.replicate(env, 1, lives=slice(n))
    state = source.start()
    first = source.observe(state)
    sensors = first.shape[1]
    width = sensors + sum(counts[:4])

    def draw(k):
        return torch.rand(n, k, generator=generator, device=device, dtype=env.u.dtype)

    def repeat(x):
        return pulse.copies(x, copies)

    cls = _wrapper(type(env))
    result = cls.__new__(cls)
    vars(result).update(vars(env))
    keys, signs = draw(width), draw(width)
    if not any(counts[:4]):
        # A rays-only control has no outer wiring. Keep the rig's own
        # anonymous readings in their original relative order and polarity.
        keys, signs = keys.sort(1).values, torch.ones_like(signs)
    result._port_echo = repeat(torch.randint(motors, (n, echoes), device=device, generator=generator))
    result._rate_echo = repeat(0.05 + 0.75 * draw(echoes))
    result._constant = repeat(2 * draw(constants) - 1)

    if trajectories:
        # Each column follows a random cycle through distinct bodies. A
        # scripted rollout keeps the tape exogenous even if all the commands
        # change at once in a counterfactual, or a replica selects a subset.
        cycle = draw(trajectories).argsort(0)
        donor = torch.empty_like(cycle).scatter(0, cycle, cycle.roll(1, 0))
        port = torch.randint(sensors, (n, trajectories), device=device, generator=generator)
        index = (donor * sensors + port).flatten()

        def sample(x):
            return x.flatten().index_select(0, index).view(n, trajectories)

        tape = [sample(first)]
        for t, u in enumerate(source.commands.unbind(0)):
            state, _ = source.step(state, u, t)
            tape.append(sample(source.observe(state, t + 1)))
        result._foreign = repeat(torch.stack(tape, dim=1))
    else:
        result._foreign = first.new_empty((batch, len(env.commands) + 1, 0))
    if oscillators:
        # Each pulse frame is 40 ms. Build the whole tape once so every
        # simulated alternative observes the same value at the same time.
        frequency = 0.1 + 0.9 * draw(oscillators)
        amplitude = 0.05 + 0.85 * draw(oscillators)
        phase = tau * draw(oscillators)
        seconds = torch.arange(len(env.commands) + 1, dtype=first.dtype, device=device) * 0.04
        angle = phase[:, None] + tau * frequency[:, None] * seconds[None, :, None]
        result._sine = repeat(amplitude[:, None] * angle.sin())
    else:
        result._sine = first.new_empty((batch, len(env.commands) + 1, 0))
    order = keys.argsort(1)
    result._bearing = None
    if len(counts) == 5:
        # Reserve equal draws across the four ray-count treatments, after
        # the ordinary tapes. Matched twins share geometry and calibration.
        phase, gain, slots, polarity = draw(1 + 3 * 26).split((1, 26, 26, 26), 1)
        rays = counts[4]
        if rays:
            i = torch.arange(rays, dtype=first.dtype, device=device)
            result._bearing = repeat(tau * (phase + i / rays))
            result._ray_gain = repeat(0.6 + 0.9 * gain[:, :rays])
            # Insert the new ports without changing the existing signs.
            signs = torch.cat((signs.scatter(1, order, signs), polarity[:, :rays]), 1)
            order = torch.cat((keys, slots[:, :rays]), 1).argsort(1)
            signs = signs.gather(1, order)
    result._dense_order = repeat(order)
    result._dense_sign = repeat(torch.where(signs < 0.5, -1.0, 1.0))
    return result
