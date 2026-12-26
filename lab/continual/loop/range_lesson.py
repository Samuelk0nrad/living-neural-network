"""Vary the number and wiring of nearby surface readings during rotor practice."""

import torch

from .range_sensors import body_rays, box_ranges
from .rotor_lesson import RotorLesson
from .thrust_world import _rotate


class RangeLesson(RotorLesson):
    """Include actual distances, with a different scale and polarity draw per body.

    Half of scenes keep the ring of range readings unsigned as a single image
    before shuffling the entire packet. The two vertical readings are ordinary
    scalar sensors. Nothing in the packet labels either group.
    """

    def __init__(self, batch, steps, sensors, motors, device, *, variety=4, fast=1.0):
        super().__init__(batch, steps, sensors, motors, device, variety=variety, fast=fast)
        if sensors < 14:
            raise ValueError("A range lesson needs at least two additional readings")
        self.rays = body_rays(self.position, sensors - 12)
        unsigned = torch.rand(batch, 1, device=device) < 0.5
        image = (self.order >= 12) & (self.order < sensors - 2)
        self.sign = torch.where(unsigned & image, 1.0, self.sign)
        self.gain = torch.where(unsigned & image, 1.0, self.gain)
        # Vary group calibration too, including bodies with distant, dim beacons.
        self.flow_scale = 2 + torch.rand_like(self.elapsed)
        self.rate_scale = 4 + torch.rand_like(self.elapsed)
        self.beacon_scale = 2 + 2 * torch.rand_like(self.elapsed)

    def observe(self, state, t=0, *, clean=False):
        p, v, q, rates, _, goal, _, _ = state
        vectors = torch.stack((self.up, v / self.flow_scale, (goal - p) / self.beacon_scale), 1)
        up, flow, relative = _rotate(q[:, None], vectors, inverse=True).unbind(1)
        distances = box_ranges(p, q, self.region, self.rays)
        readings = torch.cat((up, flow, rates / self.rate_scale, relative, distances), 1)
        return readings.gather(1, self.order) * self.sign * self.gain
