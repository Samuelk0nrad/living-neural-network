"""Generated near-station flights. Only the simulator knows its geometry and rotor state."""

import torch
from torch.nn.functional import normalize

from .range_lesson import RangeLesson
from .range_sensors import box_ranges
from .thrust_world import _advance, _rotate


class ColdLesson(RangeLesson):
    """Four matched motors, a fixed nearby target and a cold launch in a random box.

    The state and anonymous 40 ms packet interface are the same as RangeLesson.
    Coordinates are relative to the room centre. spread controls fractional
    airframe and room variation. delay_probability draws a one-packet queue
    per life, independently of the continuous physical rotor response. Clutter
    adds two synthetic cuboids with sphere contacts. The 12-wire variant
    omits all ray readings, including occlusion, without changing the world.
    """

    # After construction step() uses only the supplied state and command.
    # Training can score clones from different instants in a single batch.
    stationary_steps = True

    def __init__(
        self,
        batch,
        steps,
        sensors,
        motors,
        device,
        *,
        variety=4,
        fast=1.0,
        spread=0.05,
        delay_probability=0.5,
        clutter=False,
    ):
        if sensors not in (12, 38) or motors != 4 or fast != 1.0:
            raise ValueError("ColdLesson needs 12 or 38 sensors, 4 motors and 40 ms packets")
        if not (0 <= spread <= 0.2 and 0 <= delay_probability <= 1):
            raise ValueError("Expected 0..0.2 spread and 0..1 probability of delayed delivery")
        # Always draw the full wiring so all later physical draws stay paired.
        super().__init__(batch, steps, 38, motors, device, variety=variety, fast=fast)

        def uniform(width=1):
            return torch.rand(batch, width, device=device)

        def varied(nominal, width=1):
            return nominal * (1 + spread * (2 * uniform(width) - 1))

        # Wrench = linear acceleration and body angular accelerations for
        # unit rotor fractions. Opposite arms stay symmetric on every draw.
        self.gravity = varied(9.81)
        lift = self.gravity * varied(2.4) / 4
        arm = varied(4.8)
        yaw = varied(0.5)
        axes = torch.cat((self.elapsed, arm, arm, yaw), 1)
        # Construct geometry on the current device. During graph capture we
        # cannot copy host constants into the repeated training step.
        unit = torch.ones_like(self.elapsed)

        def row(*values):
            return torch.cat(tuple(unit * x for x in values), 1)

        mix = torch.stack((row(1, 1, 1, 1), row(-1, 1, 1, -1), row(-1, -1, 1, 1), row(1, -1, 1, -1)), 1)
        self.wrench = (lift * axes)[:, :, None] * mix
        self.drag = varied(0.25)
        self.spin_drag = varied(1.0) * row(0.8, 0.8, 0.5)
        self.tau = varied(0.060).expand_as(self.u)
        self.lag = 0.040 * (uniform() < delay_probability).to(self.u.dtype)
        self.initial_drive = torch.zeros_like(self.u)
        self.switch = torch.full_like(self.switch, -1)
        self.rest = torch.full_like(self.rest, 25)  # 40 ms units
        self.region = varied(1.0, 3) * row(5.0, 5.0, 2.0) - 0.2

        # No catalogue of starts. Vary position, direction, range and yaw.
        # Half are exactly still and level, the remainder have small motion.
        self.position = (2 * uniform(3) - 1) * row(1.2, 1.2, 0.25)
        self.position = self.position - 0.5 * self.up
        direction = normalize(torch.randn_like(self.position), dim=1)
        self.goal = self.position + 0.5 * uniform() * direction
        self.q = normalize(torch.cat((self.q[:, :1], 0.15 * self.q[:, 1:3], self.q[:, 3:]), 1), dim=1)
        self.velocity = self.velocity * 0.1
        self.rates = self.rates * 0.1
        self.clutter = clutter
        if clutter:
            # Place one block on either side along a random horizontal axis.
            # Inner faces at least 2.15 m from centre leave the start and goal clear.
            swap = uniform() < 0.5
            side = torch.where(uniform() < 0.5, -1.0, 1.0) * row(1, -1)

            def axes(a, b, z):
                return torch.stack((torch.where(swap, b, a), torch.where(swap, a, b), z), 2)

            width = 0.1 + 0.25 * uniform(2)
            self.blocks = axes(side * (2.15 + uniform(2) + width), 2 * uniform(2) - 1, uniform(2) - 0.5)
            self.half = axes(width, 0.4 + 2.4 * uniform(2), 0.35 + 0.7 * uniform(2))

        # Scalar wires have random signs, image pixels do not. All are shuffled.
        if sensors == 12:
            # Stable, fixed-size selection preserves packet order under graph capture.
            keep = (self.order >= 12).int().argsort(dim=1, stable=True)[:, :12]
            self.order = self.order.gather(1, keep)
            self.sign = self.sign.gather(1, keep)
            self.sensors = sensors
            del self.rays, self.phase, self.frequency
        else:
            self.sign = torch.where((self.order >= 12) & (self.order < 36), 1.0, self.sign)
        self.gain = torch.ones_like(self.sign)
        self.flow_scale = 2 * self.elapsed
        self.rate_scale = self.beacon_scale = 4 * self.elapsed

        # A first-order response sampled at 5 ms endpoints. Precompute the
        # coefficients once per life. pulse.replicate expects a leading life axis.
        self.times = (0.005 * torch.arange(1, 9, device=device, dtype=self.u.dtype)).expand(batch, 8)
        self.response = -torch.expm1(-self.times / self.tau[:, :1])

    def _arrival(self, lag):
        return -torch.expm1(-(self.times - lag).clamp_min(0) / self.tau[:, :1])

    def _ranges(self, p, q):
        readings = box_ranges(p, q, self.region, self.rays)
        if not self.clutter:
            return readings
        direction = _rotate(q[:, None], self.rays)[:, :, None]
        gap = self.blocks[:, None] - p[:, None, None]
        half = self.half[:, None]
        parallel = direction.abs() < 1e-6
        speed = torch.where(parallel, 1.0, direction)
        a, b = (gap - half) / speed, (gap + half) / speed
        # Parallel axes impose no constraint inside the slab and rule it
        # out otherwise. Five metres is beyond the sensor's effective reach.
        near = torch.where(parallel, torch.where(gap.abs() <= half, -5.0, 5.0), torch.minimum(a, b)).amax(-1)
        far = torch.where(parallel, 5.0, torch.maximum(a, b)).amin(-1)
        hit = torch.where((near <= far) & (far > 0), near, 5.0).amin(-1)
        return torch.maximum(readings, 1 - ((hit - 0.2) / 4).clamp(0, 1))

    def observe(self, state, t=0, *, clean=False):
        p, v, q, rates, _, goal, _, _ = state
        beacon = (goal - p) / self.beacon_scale
        beacon = beacon / (0.5 * beacon.norm(dim=1, keepdim=True)).clamp_min(1)
        vectors = torch.stack((self.up, v / self.flow_scale, beacon), 1)
        up, flow, relative = _rotate(q[:, None], vectors, inverse=True).unbind(1)
        readings = (up, flow, rates / self.rate_scale, relative)
        if self.sensors == 38:
            readings += (self._ranges(p, q),)
        return torch.cat(readings, 1).gather(1, self.order) * self.sign

    def _forces(self, drive, pending, u, wait):
        # Superpose the two command holds. Compute all eight endpoints at once.
        old = 0.5 + 0.5 * (pending * self.flip).gather(1, self.motor_order)
        new = 0.5 + 0.5 * (u * self.flip).gather(1, self.motor_order)
        arrival = self._arrival(self.lag if wait is None else self.lag + 0.08 * wait)
        rotor = (
            drive[:, None]
            + self.response[:, :, None] * (old - drive)[:, None]
            + arrival[:, :, None] * (new - old)[:, None]
        )
        force = (rotor[:, :, None] * self.wrench[:, None]).sum(-1)
        return rotor[:, 3], rotor[:, 7], force[:, :4], force[:, 4:]

    def _damping(self, rates):
        # Iz / Ix = Iz / Iy = 1.6. Euler's gyroscopic term vanishes about z.
        x, y, z = rates.unbind(1)
        return 0.6 * torch.stack((-y * z, x * z, torch.zeros_like(z)), 1) - self.spin_drag * rates

    def _tick(self, state, end_drive, forces):
        p, v, q, rates, rest, goal, _, _ = state
        # One midpoint per 20 ms tick. Average the four endpoint impulses
        # exactly for velocities. Earlier impulses contribute longer to pose.
        a, b, c, d = forces.unbind(1)
        mean = (a + b + c + d) * 0.25
        early = (4 * a + 3 * b + 2 * c + d) * 0.1
        damping = self._damping(rates + 0.0075 * (mean[:, 1:] + self._damping(rates)))
        spin = rates + 0.02 * (mean[:, 1:] + damping)
        angle = rates + 0.0125 * (early[:, 1:] + damping)
        orientation = _advance(q, 0.01 * angle)
        axis = _rotate(_advance(q, 0.00625 * angle), self.up.to(q))
        accel = axis * mean[:, :1] - self.gravity * self.up - self.drag * v
        drag = self.drag * (v + 0.0075 * accel)
        velocity = v + 0.02 * (axis * mean[:, :1] - self.gravity * self.up - drag)
        position = p + 0.02 * (v + 0.0125 * (axis * early[:, :1] - self.gravity * self.up - drag))

        hit = (position.abs() > self.region).any(1, keepdim=True)
        if self.clutter:
            gap = ((position[:, None] - self.blocks).abs() - self.half).clamp_min(0)
            hit = hit | (gap.square().sum(-1) < 0.2**2).any(1, keepdim=True)
        stopped = rest > 0
        inactive = stopped | hit
        remaining = torch.where(stopped, (rest - 0.5).clamp_min(0), torch.where(hit, self.rest, 0.0))
        launch = stopped & (remaining == 0)
        distance = (position - goal).norm(dim=1, keepdim=True)
        value = -0.4 + 0.6 * (1 - distance / 12).clamp_min(0) + 0.8 * (-(distance / 0.7).square()).exp()

        # Preserve the last heading on cold relaunch. Keep the same goal.
        fixed = torch.where(stopped, p, position).detach()
        held = torch.where(stopped, q, orientation).detach()
        w, x, y, z = held.unbind(1)
        half = 0.5 * torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        level = torch.cat((half.cos()[:, None], self.level[:, 1:3], half.sin()[:, None]), 1)
        release = torch.cat(
            (fixed[:, :2].clamp(-self.region[:, :2] + 0.4, self.region[:, :2] - 0.4), self.position[:, 2:]), 1
        )
        if self.clutter:
            release = self.position  # known-clear generated site
        return (
            torch.where(launch, release, torch.where(inactive, fixed, position)),
            torch.where(inactive, 0.0, velocity),
            torch.where(launch, level, torch.where(inactive, held, orientation)),
            torch.where(inactive, 0.0, spin),
            remaining,
            goal,
            torch.where(inactive, 0.0, end_drive),
        ), torch.where(inactive, -1.0, value)

    def step(self, state, u, t, *, wait=None):
        u = u.clamp(-1, 1)
        mid, end, first, second = self._forces(state[6], state[7], u, wait)
        middle, early = self._tick(state, mid, first)
        # A launch on the first tick needs a fresh second half spin-up.
        restart = state[4] == 0.5
        # Reset the carry-over from the first four substeps only.
        correction = torch.where(restart, mid, 0.0)[:, None] * (1 - self.response[:, :4, None])
        second = second - (correction[:, :, None] * self.wrench[:, None]).sum(-1)
        end = end - correction[:, -1]
        after, late = self._tick((*middle, u), end, second)
        return (*after, u), 0.5 * (early + late)
