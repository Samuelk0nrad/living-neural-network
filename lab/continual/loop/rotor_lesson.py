"""Opt-in motor and launch variation for short multirotor practice."""

import torch
from torch.nn.functional import normalize

from .thrust_world import ThrustWorld


class RotorLesson(ThrustWorld):
    """Broaden the initial state and propulsion draws of ThrustWorld.

    Half the bodies have matched motors. Full lift ranges from 1.4 to 2.8
    times weight. The effective radial gain ranges from 2.5 to 8.125 per m.
    Half the starts are level and still. Independently, the rotors start
    stopped, at half thrust or warm with some spread across motors.

    Only the first launch changes. The queue starts with the usual neutral
    command. Box contacts and relaunches use the ordinary step unchanged.
    """

    def __init__(self, batch, steps, sensors, motors, device, *, variety=4, fast=1.0):
        super().__init__(batch, steps, sensors, motors, device, variety=variety, fast=fast)
        draws = torch.rand(batch, 6 + motors, device=device)
        match, power, arm, pose, spool, warm = draws[:, :6].split(1, dim=1)

        # A matched set shares one response time and one efficiency. Use the
        # first motor's draw to retain the full 15..85 ms range across sets.
        matched = match < 0.5
        self.tau = torch.where(matched, self.tau[:, :1], self.tau)
        original = self.wrench[:, 0]
        share = torch.where(matched, 1 / motors, original / original.sum(1, keepdim=True))
        lift = self.gravity * (1.4 + 1.4 * power) * share
        # Preserve ring geometry and reaction torque per unit thrust. Vary
        # arm / inertia for the whole airframe so opposing arms stay balanced.
        moments = self.wrench[:, 1:] / original[:, None]
        radial = moments[:, :2] * (1 + 0.25 * arm[:, None])
        self.wrench = lift[:, None] * torch.cat((torch.ones_like(lift[:, None]), radial, moments[:, 2:]), 1)

        # Keep the existing position, heading and target distribution.
        level = pose < 0.5
        yaw = torch.cat((self.q[:, :1], torch.zeros_like(self.q[:, 1:3]), self.q[:, 3:]), 1)
        self.q = torch.where(level, normalize(yaw, dim=1), self.q)
        self.velocity = torch.where(level, 0.0, self.velocity)
        self.rates = torch.where(level, 0.0, self.rates)
        running = 0.1 + 0.7 * warm + 0.1 * draws[:, 6:]
        self.initial_drive = torch.where(spool < 1 / 3, 0.0, torch.where(spool < 2 / 3, 0.5, running))

    def start(self):
        state = super().start()
        return (*state[:6], self.initial_drive, state[7])
