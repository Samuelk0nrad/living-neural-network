"""Random multirotors for differentiable physical practice on anonymous ports.

The CPU checks in lab/tests/test_loop_thrust_world.py cover force balance,
rotation, lag, gradients, contact, packet wiring and both shared loop losses.
"""

import math

import torch
from torch.nn.functional import normalize


def _rotate(q, v, *, inverse=False):
    """Apply a scalar-first unit quaternion to one or more vectors per row."""
    axis = -q[..., 1:] if inverse else q[..., 1:]
    return v + 2 * torch.linalg.cross(axis, torch.linalg.cross(axis, v) + q[..., :1] * v)


def _advance(q, half_angle):
    """Right multiply by (1, half_angle) and renormalize, including at zero spin."""
    real, xyz = q[:, :1], q[:, 1:]
    scalar = real - (xyz * half_angle).sum(1, keepdim=True)
    vector = xyz + real * half_angle + torch.linalg.cross(xyz, half_angle)
    return normalize(torch.cat((scalar, vector), 1), dim=1)


class ThrustWorld:
    """A ring of 4..6 independent rotors in a world with +z up.

    State is (position in m, velocity in m/s, body-to-world quaternion, body
    rates in rad/s, rest in 40 ms ticks, goal in m, rotor thrust fractions,
    pending port commands). One clock unit is 80 ms. Each interval lasts 40 ms
    with probability fast and 80 ms otherwise. Use fast=1 for online.live.

    Commands in [-1, 1] map through random polarity and wiring to [0, 1]
    thrust. A 0..40 ms queue precedes a first-order response (15..85 ms).
    Optional wait adds clock units of delay, capped at one interval in total.
    Full lift is 1.7..2.4 times weight, gravity 6..12.5 m/s². The four rows
    of wrench give lift in m/s² and angular acceleration in rad/s² per rotor
    at full drive. Linear and angular drag rates are 0.05..0.85 and
    0.25..3.2 per second. We approximate inertia as spherical, limit each
    rate to ±12 rad/s and use one midpoint integration per interval.

    Contact with a box face (half widths 1.75..3.5 m, half height 1.25..2.25 m)
    stops motion. After 6..18 ticks, rounded up to the next packet, relaunch
    at the origin with level attitude and neutral motors. Contact and downtime
    score -1. In flight the score is 2/(1+(distance/scale)²)-1 with a
    0.65..1.35 m scale. A goal can change once per trajectory.

    Each packet has 12..38 signed, scaled and shuffled scalars. The core is
    world up, velocity / (3 m/s), rate / (5 rad/s) and relative goal / (2 m),
    all in body axes. Extra ports read independent oscillators. Gains have
    magnitude 0.6..1.4. The variety field is for loop compatibility only.
    Observation and stepping use no fresh draws and leave their inputs intact.
    """

    def __init__(self, batch, steps, sensors, motors, device, *, variety=4, fast=1.0):
        if batch < 1 or steps < 1 or not 12 <= sensors <= 38 or motors not in (4, 5, 6) or not 0 <= fast <= 1:
            raise ValueError("Need positive batch and steps, 12..38 sensors, 4..6 motors and fast in [0, 1]")
        self.batch, self.steps, self.sensors, self.motors = batch, steps, sensors, motors
        self.variety, self.fast = variety, fast

        def draw(lo, hi, width=1):
            return lo + (hi - lo) * torch.rand(batch, width, device=device)

        def signs(width):
            return torch.where(draw(0, 1, width) < 0.5, -1.0, 1.0)

        self.elapsed = torch.ones(batch, 1, device=device)
        self.price = torch.zeros_like(self.elapsed)
        self.u = torch.zeros(batch, motors, device=device)
        self.noise = 2 * torch.rand(steps, batch, motors, device=device) - 1
        self.commands = 2 * torch.rand_like(self.noise) - 1
        self.periods = torch.where(torch.rand(steps, batch, 1, device=device) < fast, 0.5, 1.0)

        # A rotor at (x, y) pushing along +z produces a moment along (y, -x).
        # Balance counter-rotation also on the odd ring with unequal groups.
        index = torch.arange(motors, device=device)
        angle = draw(-math.pi, math.pi) + index * (2 * math.pi / motors)
        spin = 1 - 2 * (index % 2) - (motors % 2) / motors
        arm = draw(2.5, 6.5)
        reaction = draw(0.35, 1.3) * signs(1) * spin
        moments = torch.stack((arm * angle.sin(), -arm * angle.cos(), reaction), 1)
        self.gravity = draw(6, 12.5)
        efficiency = draw(0.90, 1.10, motors)
        lift = self.gravity * draw(1.7, 2.4) * efficiency / efficiency.sum(1, keepdim=True)
        self.wrench = torch.cat((lift[:, None], lift[:, None] * moments), 1)
        self.motor_order = draw(0, 1, motors).argsort(1)
        self.flip = signs(motors)
        self.lag = draw(0, 12).floor().sub(5).clamp(0, 4) * 0.01
        self.tau = draw(0.015, 0.085, motors)
        self.drag = draw(0.05, 0.85)
        self.spin_drag = draw(0.25, 3.2)

        self.region = torch.cat((draw(1.75, 3.5, 2), draw(1.25, 2.25)), 1)
        self.rest = draw(6, 19).floor()
        self.scale = draw(0.65, 1.35)
        self.goal = draw(-0.55, 0.55, 3) * self.region
        self.other = draw(-0.55, 0.55, 3) * self.region
        self.switch = torch.where(draw(0, 1) < 0.35, (steps * draw(0.2, 0.8)).floor(), -1.0)
        near = self.goal + draw(-0.12, 0.12, 3) * self.region
        self.position = torch.where(draw(0, 1) < 0.5, near, draw(-0.5, 0.5, 3) * self.region)
        self.velocity = draw(-0.6, 0.6, 3)
        self.rates = draw(-0.75, 0.75, 3)
        half_yaw = draw(-math.pi / 2, math.pi / 2)
        self.q = normalize(torch.cat((half_yaw.cos(), draw(-0.1, 0.1, 2), half_yaw.sin()), 1), dim=1)
        self.up = torch.cat((torch.zeros_like(self.position[:, :2]), self.elapsed), 1)
        self.level = torch.cat((self.elapsed, torch.zeros_like(self.position)), 1)

        self.sign = signs(sensors)
        self.gain = draw(0.6, 1.4, sensors)
        self.order = draw(0, 1, sensors).argsort(1)
        self.phase = draw(-math.pi, math.pi, sensors - 12)
        self.frequency = draw(0.01, 0.5, sensors - 12)  # radians per packet

    def interval(self, t):
        return self.periods[t]

    def since(self, t):
        return self.interval(t - 1) if t else self.elapsed

    def start(self):
        return (
            self.position,
            self.velocity,
            self.q,
            self.rates,
            torch.zeros_like(self.elapsed),
            self.goal,
            torch.full_like(self.u, 0.5),
            self.u,
        )

    @staticmethod
    def packet_active(state):
        return state[4][:, 0] == 0  # No remaining downtime.

    def observe(self, state, t=0, *, clean=False):
        p, v, q, rates, _, goal, _, _ = state
        vectors = torch.stack((self.up, v / 3, (goal - p) / 2), 1)
        up, flow, relative = _rotate(q[:, None], vectors, inverse=True).unbind(1)
        readings = torch.cat((up, flow, rates / 5, relative), 1)
        if self.sensors > 12:
            readings = torch.cat((readings, (self.phase + t * self.frequency).sin()), 1)
        return readings.gather(1, self.order) * self.sign * self.gain

    @staticmethod
    def issued(command, t):
        return command

    @staticmethod
    def feedback(reward, t):
        return reward

    def _actuate(self, drive, pending, u, dt, wait):
        """Integrate both holds exactly, including their contribution to impulse."""
        lag = self.lag if wait is None else self.lag + 0.08 * wait
        old_time = torch.minimum(lag, dt)
        new_time = dt - old_time
        old = 0.5 + 0.5 * (pending * self.flip).gather(1, self.motor_order)
        new = 0.5 + 0.5 * (u * self.flip).gather(1, self.motor_order)
        middle = torch.lerp(drive, old, -torch.expm1(-old_time / self.tau))
        end = torch.lerp(middle, new, -torch.expm1(-new_time / self.tau))
        # Integrate tau * d(drive)/dt = target - drive over the interval.
        mean = (old_time * old + new_time * new - self.tau * (end - drive)) / dt
        return end, (self.wrench * mean[:, None]).sum(2)

    def step(self, state, u, t, *, wait=None):
        p, v, q, rates, rest, goal, drive, pending = state
        goal = torch.where(self.switch == t, self.other, goal)
        period = self.interval(t)
        dt = 0.08 * period
        u = u.clamp(-1, 1)
        drive, force = self._actuate(drive, pending, u, dt, wait)
        angular = force[:, 1:] - self.spin_drag * rates
        spin = (rates + dt * angular / (1 + 0.5 * dt * self.spin_drag)).clamp(-12, 12)
        orientation = _advance(q, 0.25 * dt * (rates + spin))
        axis = _rotate(normalize(q + orientation, dim=1), self.up.to(q))
        accel = axis * force[:, :1] - self.gravity * self.up - self.drag * v
        velocity = v + dt * accel / (1 + 0.5 * dt * self.drag)
        position = p + 0.5 * dt * (v + velocity)

        hit = (position.abs() >= self.region).any(1, keepdim=True)
        stopped = rest > 0
        inactive = hit | stopped
        remaining = torch.where(stopped, (rest - 2 * period).clamp_min(0), torch.where(hit, self.rest, 0.0))
        launch = stopped & (remaining == 0)
        distance2 = (position - goal).square().sum(1, keepdim=True)
        reward = torch.where(inactive, -1.0, 2 / (1 + distance2 / self.scale.square()) - 1)

        # A contact ends the smooth trajectory. Keep the final pose observable
        # through downtime and discard stale commands before the next flight.
        def pose(previous, current, reset):
            fixed = torch.where(stopped, previous, current).detach()
            return torch.where(launch, reset, torch.where(inactive, fixed, current))

        return (
            pose(p, position.clamp(-self.region, self.region), 0.0),
            torch.where(inactive, 0.0, velocity),
            pose(q, orientation, self.level),
            torch.where(inactive, 0.0, spin),
            remaining,
            goal,
            torch.where(launch, 0.5, torch.where(inactive, 0.0, drive)),
            torch.where(inactive, 0.0, u),
        ), reward
