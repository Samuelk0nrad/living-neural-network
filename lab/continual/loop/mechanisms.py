"""Alternative training mechanics with the same two drives and anonymous rig interface."""

import torch

from .rigs import Rig

# Convert the signed angular drive to lateral acceleration at a 10 cm radius.
RADIUS = 0.1
LENGTH = 0.6
LOAD = 0.2  # Point mass as a fraction of total moving mass.


def _translation(v, lift, torque, drag, gravity):
    """External force per unit total mass. The common drive points straight up."""
    return torch.cat((RADIUS * torque, lift - gravity), dim=1) - drag * v


class Twin(Rig):
    """A directly driven platform carrying an independently sprung angle sensor."""

    def accelerations(self, v, a, w, lift, torque):
        linear = _translation(v, lift, torque, self.drag, self.gravity)
        # Unit static deflection under unit drive differential. The sensor is
        # observable, but neither a force direction nor a collision condition.
        stiffness = self.turn.abs()
        angular = torque - stiffness * a - (stiffness.sqrt() + self.spin_drag) * w
        return linear, angular

    def angle_hit(self, a):
        return torch.zeros_like(a, dtype=torch.bool)


class Swing(Rig):
    """A planar carriage with a hanging point mass on a rigid, massless rod.

    Position, velocity, target and travel limits refer to the carriage. The
    angle limit bounds the swing. There is no separate payload collision test.
    """

    def accelerations(self, v, a, w, lift, torque):
        # The angle starts at downward vertical and increases toward the right.
        sin, cos = a.sin(), a.cos()
        radial = torch.cat((sin, -cos), dim=1)
        tangent = torch.cat((cos, sin), dim=1)
        centre = _translation(v, lift, torque, self.drag, self.gravity)
        # Solve the tangential equation for the load together with the total
        # linear momentum equation. Gravity accelerates both masses equally.
        along = (centre * tangent).sum(dim=1, keepdim=True) + self.gravity * sin
        angular = -(along / LENGTH + self.spin_drag * w) / (1 - LOAD)
        carriage = centre + LOAD * LENGTH * (w.square() * radial - angular * tangent)
        return carriage, angular
