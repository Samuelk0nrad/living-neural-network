"""Body-mounted range sensors for box-shaped practice rooms."""

import math

import torch

from .thrust_world import _rotate


def body_rays(position, count=26):
    """Unit vectors with the leading dimensions, dtype and device of position.

    The full array has eight headings at each of +40°, 0° and −40°, then
    down and up. Smaller arrays keep the poles and subsample the rings.
    """
    if not 1 <= count <= 26:
        raise ValueError("Expected 1..26 range sensors")
    rings = max(count - 2, 0)
    i = torch.arange(count, device=position.device)
    slot = (24 * i // max(rings, 1)).to(position.dtype)
    azimuth = (slot % 8) * (math.pi / 4)
    elevation = (1 - (slot / 8).floor()) * math.radians(40)
    horizontal = torch.where(i < rings, elevation.cos(), 0.0)
    z = torch.where(i < rings, elevation.sin(), 2 * (i - rings) - 1)
    rays = torch.stack((horizontal * azimuth.cos(), horizontal * azimuth.sin(), z), -1)
    return rays.expand(*position.shape[:-1], count, 3)


def box_ranges(p, q, region, rays, *, radius=0.2, reach=4.0):
    """Unsigned proximity per ray, from zero at full reach to one at contact.

    p is the centre in metres, q a scalar-first body-to-world unit quaternion.
    As in ThrustWorld, ±region bounds the centre. The actual walls are one
    radius farther out. Input rays (..., count, 3) are body-frame unit vectors.
    Only the resulting scalars go through the simulator's ordinary wiring.
    """
    batch = torch.broadcast_shapes(q.shape[:-1], rays.shape[:-2])
    direction = _rotate(q.expand(*batch, 4)[..., None, :], rays.expand(*batch, -1, 3))
    speed = direction.abs()
    # Offset the room by one radius, then start the ray at the body's
    # surface. The two offsets cancel exactly along a face normal.
    gap = region[..., None, :] - p[..., None, :] * direction.sign() + radius * (1 - speed)
    # A parallel axis has no intersection. Keep even the unused quotient
    # finite so zero cotangents cannot produce NaNs in backward.
    parallel = speed < 1e-6
    distance = torch.where(parallel, reach, gap / torch.where(parallel, 1.0, speed))
    return 1 - (distance.amin(-1) / reach).clamp(0, 1)
