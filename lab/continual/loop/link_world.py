"""Random planar linkages for training on anonymous sensor and motor ports."""

import math

import torch


class LinkWorld:
    """A chain of freely rotating joints, with a damped load at the tip.

    Relative angles are in radians, velocities in radians/s and reach is one.
    Inertia is concentrated in geared rotors. The links are massless, with no
    contacts, joint stops or gravity. Tip drag couples the joints through the
    instantaneous geometry. A second pose of the same chain supplies a reachable
    target. Neither this pose nor any wiring or event labels reach the controller.

    The clock uses 80 ms units. Each interval independently lasts 40 ms with
    probability fast, otherwise 80 ms. Online training uses fast=1. The
    variety field is retained for the training interface only.

    State holds angles, speeds, filtered drives, the raw command in flight and
    cached joint-to-tip vectors. All exogenous draws are fixed for a life so
    counterfactual steps can share the same state and event tape.
    """

    def __init__(self, batch, steps, sensors, motors, device, *, variety=4, fast=1.0):
        if not 2 <= motors <= 6 or not motors + 2 <= sensors <= 24:
            raise ValueError("Expected 2–6 motors and between motors + 2 and 24 sensors")
        if min(batch, steps) < 1 or not 0 <= fast <= 1:
            raise ValueError("Invalid batch, duration or fast interval probability")
        self.batch, self.steps = batch, steps
        self.sensors, self.motors = sensors, motors
        self.variety, self.fast = variety, fast

        def draw(width=1, lo=0.0, hi=1.0):
            return lo + (hi - lo) * torch.rand(batch, width, device=device)

        def signs(width):
            return torch.where(draw(width) < 0.5, -1.0, 1.0)

        lengths = draw(motors, 0.5, 1.5)
        self.length = lengths / lengths.sum(1, keepdim=True)
        self.base = draw(1, -math.pi, math.pi)
        self.angle = draw(motors, -1.7, 1.7)
        target = self.angle + draw(motors, -1, 1) * draw(1, 0.35, 1.7)
        self.goal = self.arms(target)[:, 0]
        self.scale = draw(1, 0.25, 0.7)
        self.inertia = draw(motors, 0.9, 1.6)
        self.damping = draw(motors, 3, 6)
        self.drag = draw(1, 0.15, 0.85)
        self.gain = signs(motors) * draw(motors, 10, 27)
        self.motor_order = draw(motors).argsort(1)
        self.delay = (draw(motors) < 0.6) * draw(motors, 0, 0.45)
        # A subset of ports can lose strength or reverse polarity. Change
        # only the delivered signal, never inject a pose or velocity jump.
        when = (steps * draw(1, 0.25, 0.75)).floor().clamp_min(1)
        self.change = torch.where(draw() < 0.4, when, -1.0)
        selected = draw(motors).argsort(1) < draw(1, 1, motors + 1).floor()
        factor = torch.where(draw(motors) < 0.5, -1.0, draw(motors, 0.3, 0.8))
        self.after = torch.where(selected, factor, 1.0)

        # Always include two displacement readings and one encoder per joint.
        # Sample quadrature, speed and effort next. Wider layouts add projections
        # of joint-to-tip displacement along randomly mounted sensing axes.
        self.phase = draw(motors, -math.pi, math.pi)
        extra = sensors - motors - 2
        self.view = draw(3 * motors).argsort(1)[:, :extra]
        self.mount = None
        if extra > 3 * motors:
            width = extra - 3 * motors
            self.mount = torch.randint(motors, (batch, width), device=device)
            axis = draw(width, -math.pi, math.pi)
            self.axis = torch.stack((axis.cos(), axis.sin()), 2)
        self.order = draw(sensors).argsort(1)
        self.sign = signs(sensors)
        self.calibration = draw(sensors, 0.55, 1.5)

        self.u = torch.zeros_like(self.angle)
        self.elapsed = torch.ones_like(self.scale)
        self.price = torch.zeros_like(self.elapsed)
        self.noise = 2 * torch.rand(steps, batch, motors, device=device) - 1
        self.commands = 2 * torch.rand(steps, batch, motors, device=device) - 1
        quick = torch.rand(steps, batch, 1, device=device) < fast
        self.periods = torch.where(quick, 0.5, 1.0)
        tau = draw(motors, 0.02, 0.09)
        self.responses = -torch.expm1(-0.08 * self.periods / tau)

    def arms(self, angles):
        """The vector from joint i to the tip sums all links at or beyond i."""
        direction = self.base + angles.cumsum(1)
        links = self.length[:, :, None] * torch.stack((direction.cos(), direction.sin()), 2)
        return links.flip(1).cumsum(1).flip(1)

    def interval(self, t):
        return self.periods[t]

    def since(self, t):
        return self.periods[t - 1] if t else self.elapsed

    def start(self):
        return self.angle, torch.zeros_like(self.u), torch.zeros_like(self.u), self.u, self.arms(self.angle)

    def observe(self, state, t=0, *, clean=False):
        angle, speed, drive, _, arms = state
        encoder = angle + self.phase
        parts = [self.goal - arms[:, 0], encoder.sin()]
        if self.view.shape[1]:
            bank = torch.cat((encoder.cos(), speed * 0.2, drive), 1)
            parts.append(bank.gather(1, self.view))
        if self.mount is not None:
            vectors = arms.gather(1, self.mount[:, :, None].expand_as(self.axis))
            parts.append((vectors * self.axis).sum(2))
        return torch.cat(parts, 1).gather(1, self.order) * self.sign * self.calibration

    @staticmethod
    def issued(u, t):
        return u

    @staticmethod
    def feedback(reward, t):
        return reward

    def step(self, state, u, t, *, wait=None):
        """Advance 40 or 80 ms with semi-implicit Euler and score the new tip."""
        angle, speed, drive, pending, arms = state
        period = self.periods[t]
        # Approximate transport by the mean command over this interval, then
        # apply first-order rotor response. The queue stays in raw port order.
        delay = self.delay if wait is None else self.delay + wait
        fraction = (delay / period).clamp(max=1.0)
        request = (1 - fraction) * u + fraction * pending
        changed = (self.change >= 0) & (self.change <= t)
        delivered = request * torch.where(changed, self.after, 1.0)
        force = delivered.gather(1, self.motor_order)
        drive = drive + self.responses[t] * (force - drive)

        # The columns of the tip Jacobian J are the arms rotated by 90 degrees.
        # That common rotation cancels in J.T @ J. Drag therefore dissipates
        # exactly drag * |J @ speed|^2 in continuous time, even at singular poses.
        motion = (arms * speed[:, :, None]).sum(1, keepdim=True)
        load = self.drag * (arms * motion).sum(2)
        torque = self.gain * drive - self.damping * speed - load
        dt = 0.08 * period
        speed = speed + dt * torque / self.inertia
        angle = angle + dt * speed
        arms = self.arms(angle)
        distance2 = (self.goal - arms[:, 0]).square().sum(1, keepdim=True)
        reward = 2 / (1 + distance2 / self.scale.square()) - 1
        return (angle, speed, drive, u, arms), reward
