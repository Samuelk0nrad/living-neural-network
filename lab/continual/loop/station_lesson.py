"""Short-range, fixed-target practice in the randomized multirotor simulator."""

import math

import torch
from torch.nn.functional import normalize

from lab.continual.loop.range_lesson import RangeLesson


class StationLesson(RangeLesson):
    """Start near a stationary goal with warm motors and sometimes disturb the flight.

    Only the simulator changes. Observations, queued commands, reward, contacts
    and relaunches follow RangeLesson. Each life has its own unobserved impulse.
    """

    def __init__(self, batch, steps, sensors, motors, device, *, variety=4, fast=1.0):
        super().__init__(batch, steps, sensors, motors, device, variety=variety, fast=fast)

        # Range readings replace all extra oscillators. Reuse two unused phase
        # and frequency pairs and the disabled second goal to preserve the RNG
        # stream of a matched RangeLesson, including subsequent training lives.
        radius_draw, gust_draw = ((self.frequency[:, :2] - 0.01) / 0.49).split(1, dim=1)
        heading, clock = self.phase[:, :2].split(1, dim=1)
        self.switch = torch.full_like(self.switch, -1)
        # One quarter start exactly on target. The others span 0..0.5 m.
        # Each goal has at least 0.45 * 1.25 m clearance from every boundary.
        radius = (radius_draw - 0.25).clamp_min(0) * (0.5 / 0.75)
        self.position = self.goal + radius * normalize(self.other / self.region, dim=1)

        # Keep the inherited level, motionless starts. Reduce the tilt and
        # residual motion on the other half, retaining the sampled yaw.
        self.q = normalize(torch.cat((self.q[:, :1], 0.2 * self.q[:, 1:3], self.q[:, 3:]), 1), dim=1)
        self.velocity = 0.2 * self.velocity
        self.rates = 0.2 * self.rates
        # Initialize physical thrust within 4% of equal shares of weight.
        # The controller still sees a neutral previous command and queue.
        trim = self.gravity / (motors * self.wrench[:, 0])
        self.initial_drive = trim * (0.96 + 0.08 * self.initial_drive)

        # Half are calm. Otherwise apply one horizontal velocity impulse
        # of up to 0.3 m/s during the second quarter, leaving time to recover.
        self.kick_at = (steps * (0.375 + clock / (8 * math.pi))).floor().long()
        speed = 0.6 * (gust_draw - 0.5).clamp_min(0)
        self.kick = speed * torch.cat((heading.cos(), heading.sin(), torch.zeros_like(heading)), 1)

    def step(self, state, u, t, *, wait=None):
        active = (self.kick_at == t) & (state[4] <= 0)
        velocity = state[1] + torch.where(active, self.kick, 0.0)
        return super().step((state[0], velocity, *state[2:]), u, t, wait=wait)
