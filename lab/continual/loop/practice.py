"""Random differentiable training worlds. No native test bodies or expert actions."""

import math

import torch

from .config import MESSAGES, UTILITY, VOLATILITY


class Practice:
    """Independent planar mechanisms under latent drive, friction and motor delay.

    Velocity is displacement per 80 ms. The two hidden coordinates are observed
    through signed, unlabelled scalar sensors. The motor map changes between lives.
    """

    reversal_mask = None

    def __init__(
        self, batch, steps, sensors, motors, device, *, variety=0, fast=0.0, stabilize=None, offset_start=None
    ):
        if offset_start is not None and variety != 12:
            raise ValueError("Continuing offsets require the changing hidden goal treatment")
        self.message = variety if variety in MESSAGES.values() else None
        if self.message is not None:
            if steps < 10:
                raise ValueError("Need five unused odd-event draws")
            variety = 13  # Preserve the physical and hidden goal draws of Mixed.
        treatment = variety if variety in UTILITY else None
        if treatment is not None:
            variety = 4
        self.batch = batch
        self.fast = fast

        def uniform(width=1, lo=0.0, hi=1.0):
            return torch.rand(batch, width, device=device) * (hi - lo) + lo

        def signs(width):
            return torch.sign(uniform(width) - 0.5)

        angles = uniform(1, -math.pi, math.pi)
        angles = angles + torch.arange(motors, device=device)[None] * (math.pi / motors)
        axes = torch.stack((angles.cos(), angles.sin()), 1)
        self.axes = axes * signs(motors)[:, None] / math.sqrt(max(motors / 2, 1))
        self.gain = uniform(2, 0.042, 0.135)
        self.response = uniform(1, 0.36, 1.0)
        self.delay = (uniform() < 0.5) * uniform(1, 0.15, 0.8)
        self.drag = uniform(1, 0.55, 0.93)
        self.gravity = uniform(2, -0.003, 0.003)
        self.sign = signs(sensors)
        self.scale = uniform(1, 0.32, 0.85)
        self.x = uniform(2, -0.25, 0.25)
        self.v = torch.zeros_like(self.x)
        self.goal = uniform(2, -0.85, 0.85)
        self.u = torch.zeros(batch, motors, device=device)
        self.sensors = sensors
        self.variety = variety
        self.noise = torch.rand(steps, batch, motors, device=device) * 2 - 1
        self.commands = torch.rand(steps, batch, motors, device=device) * 2 - 1
        if self.message is not None:
            # Online supervision only queries alternatives on even events.
            # Keep exactly the Mixed physics and optimization stream.
            shift, gain, bias, sparse, cut = self.commands[1:10:2, :, :1].unbind()
            self.sparse = (sparse > 0) & (self.message != MESSAGES["affine"])
            change = (shift > 0) & (self.message != MESSAGES["sparse"])
            self.threshold = 0.8 * cut
            self.multiplier = torch.where(change, 0.625 + 0.375 * gain, 1.0)
            self.origin = (1 - self.multiplier) * bias
        self.elapsed = torch.ones((batch, 1), device=device)
        self.price = torch.zeros_like(self.elapsed)
        if variety:
            self.axes = self.axes + uniform(2 * motors, -0.28, 0.28).view(batch, 2, motors)
            self.turn = uniform(1, -1.6, 1.6) * (uniform() < 0.5)
            self.drag = uniform(1, 0.08, 0.96)
            self.gravity = uniform(2, -0.012, 0.012)
            self.gain = uniform(2, 0.05, 0.19) * (1.45 - self.drag)
            self.curve = uniform() < 0.5
            self.switched = (uniform() < 0.5) * uniform(1, 0.25, 0.8).mul(steps).floor() - 1
            self.target = uniform(2, -0.85, 0.85)
            self.drift = uniform(2, -0.018, 0.018) * (uniform() < 0.2)
        if variety >= 2:
            # An interval reward need not describe the last instant. Body
            # geometry can make axes nearly parallel or rotate as the body moves.
            self.sample = uniform(1, 0.40, 1)
            self.scale = uniform(1, 0.25, 0.85)
            self.curve = uniform() < 0.72
            self.loss_axis = torch.cat((uniform(1, 0.0, 0.18), torch.ones_like(self.turn)), 1)
            self.loss_axis = torch.where(uniform() < 0.23, self.loss_axis, 1.0)
            self.start_angle = uniform(1, -math.pi, math.pi)
            self.twist = uniform(1, -0.43, 0.43) * (uniform() < 0.48)
            self.response = uniform(1, 0.35, 1.0)
            self.gain = uniform(2, 0.035, 0.15) * (1.32 - self.drag).sqrt()
            self.gravity = uniform(2, -0.006, 0.006) * (uniform() < 0.6)
            self.zoom = uniform(2, 0.5, 1.45)
            self.view = uniform(6).argsort(1)[:, : max(0, sensors - 2)]
            self.velocity_scale = uniform(2, 1.5, 8)
            self.report = uniform(1, 0.72, 1)
        if variety in (5, 6):
            # A new objective can be visible only briefly. Sometimes an
            # exogenous force takes over during that interval. No cue, clamp,
            # goal identity or countdown bit reaches the cell.
            self.switched = uniform(1, 0.2, 0.60).mul(steps).floor()
            self.drift = self.drift * 0.3
            self.occlusion = self.switched + uniform(1, 2.0, 5.0).floor()
            self.occlusion = torch.where(uniform() < 0.72, self.occlusion, -100.0)
            self.length = uniform(1, 4.0, 17.0).floor()
            self.override = torch.where(uniform() < 0.65, uniform(1, 1.0, 7.0).floor(), 0.0)
            self.override = torch.where(self.occlusion > 0, self.override, 0.0)
            self.report = uniform(1, 0.92, 1.0)
            self.twist = self.twist * 0.6
            self.curve = uniform() < 0.58
            if variety == 6:
                # Shorter views, substantial occlusions, and enough time
                # for the latest cue to matter after external control ends.
                self.switched = uniform(1, 0.22, 0.52).mul(steps).floor()
                self.occlusion = self.switched + uniform(1, 2.0, 3.5).floor()
                self.occlusion = torch.where(uniform() < 0.8, self.occlusion, -100.0)
                self.override = torch.where(self.occlusion > 0, uniform(1, 0.0, 6.0).floor(), 0.0)
                self.length = uniform(1, 7.0, 18.0).floor()
                self.view = torch.where(
                    uniform() < 0.55, torch.arange(self.view.shape[1], device=device)[None], self.view
                )
                self.hide_force = uniform(1, 0.0, 0.75)
                self.target = uniform(2, -0.68, 0.68)
                self.loss_axis = torch.ones_like(self.loss_axis)
                self.velocity_scale = uniform(2, 2.0, 5.0)
                self.gravity = self.gravity * 0.5
                self.twist = self.twist * 0.3
                self.turn = self.turn * 0.4
        if variety in (3, 4):
            # Mix reaching with stabilization, and generalize to a broader
            # distribution of actuation scales, distractors and sensory units.
            # Each equilibrium can attract, repel, or be neutral. No controller
            # knows whether a given target is also a physical equilibrium.
            near = uniform() < (0.78 if motors == 1 else 0.22)
            if stabilize is not None:
                # When sampling more events for an existing body, preserve
                # its category before drawing any conditional world features.
                if stabilize.shape != near.shape or stabilize.dtype != torch.bool or stabilize.device != near.device:
                    raise ValueError("Expected one stabilization flag per world")
                near = stabilize
            self.x = torch.where(near, uniform(2, -0.13, 0.13), self.x)
            self.goal = torch.where(near, 0.0, self.goal)
            self.switched = torch.where(near, -1.0, self.switched)
            self.drift = torch.where(near, 0.0, self.drift)
            self.gravity = torch.where(near, uniform(2, -0.001, 0.001), self.gravity)
            self.stiffness = torch.where(near, uniform(2, -0.025, 0.15), 0.0)
            self.drag = torch.where(near, uniform(1, 0.88, 1.0), self.drag)
            self.gain = torch.where(near, uniform(2, 0.018, 0.18), self.gain)
            self.response = torch.where(near, uniform(1, 0.75, 1.0), self.response)
            self.delay = torch.where(uniform() < 0.7, torch.where(uniform() < 0.5, 0.0, 0.5), self.delay)
            self.curve = self.curve & ~near
            self.sample = uniform(1, 0.4, 0.8)
            self.view = uniform(10).argsort(1)[:, : max(0, sensors - 2)]
            self.velocity_scale = uniform(2, 2.0, 12.0)
            self.phase = uniform(2, -0.4, 0.4)
            self.target_bias = torch.where(near, 0.0, uniform(2, -0.6, 0.6) * (uniform() < 0.12))
            self.change = torch.where(uniform() < 0.12, uniform(1, 0.25, 0.7).mul(steps).floor(), -1.0)
            self.consequence = uniform(2, -0.1, 0.1)
            if variety == 4:
                # Calibrate difficulty gradually by varying observability,
                # controllability, typical speed and starting distance.
                self.stiffness = torch.where(near, uniform(2, -0.015, 0.095), 0.0)
                self.stiffness[:, 1] = self.stiffness[:, 1].clamp(max=0.0)
                self.drag = torch.where(near, uniform(1, 0.84, 0.995), self.drag)
                self.gain = self.gain * uniform(1, 0.6, 1.15)
                self.goal = self.goal * uniform(1, 0.62, 1.2)
                self.x = torch.where(near, 0.48 * self.x, self.x)
                self.scale = torch.where(near, uniform(1, 0.35, 0.9), self.scale)
                self.report = uniform(1, 0.90, 1.0)
                self.change = torch.where(uniform() < 0.5, -1.0, self.change)
                self.target_bias = self.target_bias * 0.25
                self.occlusion = torch.where(uniform() < 0.35, uniform(1, 0.15, 0.65).mul(steps).floor(), -100.0)
                self.length = uniform(1, 2.0, 11.0).floor()
                self.curve = self.curve & ~near
                self.sample = uniform(1, 0.38, 0.75)
                self.near = near
        if fast:
            # Vary actual intervals, including inside the same life. Fractional
            # steps have shorter drift, memory decay and drive integration.
            periods = torch.where(torch.rand((steps, batch, 1), device=device) < fast, 0.5, 1.0)
            self.set_periods(periods)
        self.utility = None
        if treatment in VOLATILITY:
            if steps < 2:
                raise ValueError("A goal change needs at least two physical events")
            # Match both the marginal chance of a change at each event and
            # the entire tape of offsets, indexed by number of changes.
            eligible = uniform() < 0.6
            offsets = 1.6 * torch.rand((steps, batch, 2), device=device) - 0.8
            when = torch.randint(1, steps, (1, batch, 1), device=device)
            draws = torch.rand((steps - 1, batch, 1), device=device)
            once = torch.arange(1, steps, device=device)[:, None, None] == when
            switches = once if treatment == 14 else draws < 1 / (steps - 1)
            index = torch.cat((torch.zeros_like(switches[:1]), switches)).cumsum(0)
            self.utility = torch.where(eligible, offsets.gather(0, index.expand_as(offsets)), 0.0)
        elif treatment is not None:
            # Match every random draw, including unused counterfactual ones.
            # The physical state, packet stream under fixed commands and
            # initial actuator mapping are independent of this intervention.
            shift = uniform(2, -0.8, 0.8)
            new = uniform(2, -0.8, 0.8)
            change = uniform(1, 0.25, 0.68).mul(steps).floor()
            use = uniform() < (0.2 if treatment == 13 else 0.6)
            if offset_start is not None:
                # Preserve all draws, including the independent event time and
                # destination. Only eligibility and the pre-event offset persist.
                use, shift = offset_start(use, shift)
            before = torch.where(use, shift, 0.0) if treatment != 10 else torch.zeros_like(shift)
            after = torch.where(use, new, 0.0) if treatment in (12, 13) else before
            self.utility = torch.where(torch.arange(steps, device=device)[:, None, None] < change, before, after)

    def set_periods(self, periods):
        self.periods = periods
        self.retention = self.drag.pow(periods)
        self.responses = 1 - (1 - self.response).pow(periods)
        self.impulse = (1 - self.retention) / (1 - self.drag).clamp(min=1e-6)

    def interval(self, t):
        return self.periods[t] if self.fast else self.elapsed

    def since(self, t):
        return self.interval(t - 1) if t else self.elapsed

    def start(self):
        if self.variety >= 2:
            return self.x, self.v, torch.zeros_like(self.x), self.u, self.goal, self.start_angle
        return self.x, self.v, torch.zeros_like(self.x), self.u, self.goal

    def observe(self, state, t=0, *, clean=False):
        x, v, drive, _, goal = state[:5]
        if self.variety in (3, 4):
            extras = torch.cat((v * self.velocity_scale, x, drive, x.cos(), (x + self.phase).sin()), 1)
            extra = extras.gather(1, self.view)
            offset = (goal - x) * self.zoom + self.target_bias
            if self.variety == 4 and not clean:
                offset = torch.where(self.hidden(t), 0.0, offset)
            return torch.cat((offset, extra), 1)[:, : self.sensors] * self.sign
        if self.variety >= 2:
            extra = torch.cat((v * self.velocity_scale, x, drive), 1).gather(1, self.view)
            signal = (goal - x) * self.zoom
            if self.variety in (5, 6) and not clean:
                signal = torch.where(self.hidden(t), 0.0, signal)
            return torch.cat((signal, extra), 1)[:, : self.sensors] * self.sign
        return torch.cat((goal - x, v * 3, x, drive), 1)[:, : self.sensors] * self.sign

    def hidden(self, t):
        return (self.occlusion <= t) & (t < self.occlusion + self.length)

    def feedback(self, reward, t):
        if self.message is not None:
            clipped = torch.relu(reward - self.threshold) / (1 - self.threshold)
            reward = self.multiplier * torch.where(self.sparse, clipped, reward) + self.origin
        return torch.where(self.hidden(t), 0.0, reward) if self.variety in (4, 5, 6) else reward

    def issued(self, command, t):
        if self.variety not in (5, 6):
            return command
        gap = t - self.switched - 1
        disturbance = self.commands[t] * self.hide_force if self.variety == 6 else self.commands[t]
        return torch.where((gap >= 0) & (gap < self.override), disturbance, command)

    def reversed_motors(self, t):
        event = (self.change >= 0) & (self.change <= t)
        return event if self.reversal_mask is None else event & self.reversal_mask

    def step(self, state, u, t, *, wait=None):
        x, v, drive, pending, goal = state[:5]
        delay = self.delay if wait is None else (self.delay + wait).clamp(max=1.0)
        if self.fast:
            delay = (delay / self.periods[t]).clamp(max=1.0)
        request = torch.lerp(u, pending, delay)
        if self.reversal_mask is not None:
            # The wiring acts on the command that actually reaches each motor,
            # including any fraction still in flight at the event.
            request = torch.where(self.reversed_motors(t), -request, request)
        force = (self.axes * request[:, None]).sum(2)
        if self.variety >= 2:
            drift = self.drift * self.periods[t] if self.fast else self.drift
            target = (x.detach() + self.target).clamp(-1.25, 1.25) if self.variety == 6 else self.target
            goal = torch.where(self.switched == t, target, goal + drift)
            if self.variety in (3, 4) and self.reversal_mask is None:
                force = torch.where(self.reversed_motors(t), -force, force)
            drive = torch.lerp(drive, force, self.responses[t] if self.fast else self.response)
            rotation = self.twist * drive[:, :1]
            direction = state[5] + (rotation * self.periods[t] if self.fast else rotation)
            angle = direction + self.turn * x[:, :1]
            push = self.loss_axis * drive
            force = angle.cos() * push + angle.sin() * torch.cat((-push[:, 1:], push[:, :1]), 1)
        elif self.variety:
            # Rotating actuators, drifting goals and abrupt changes.
            angle = self.turn * x[:, :1]
            force = angle.cos() * force + angle.sin() * torch.cat((-force[:, 1:], force[:, :1]), 1)
            goal = torch.where(self.switched == t, self.target, goal + self.drift)
        if self.variety < 2:
            drive = torch.lerp(drive, force, self.response)
            force = drive
        if self.fast:
            v = self.retention[t] * v + self.impulse[t] * (self.gain * force + self.gravity)
        else:
            v = self.drag * v + self.gain * force + self.gravity
        if self.variety in (3, 4):
            spring = self.stiffness * x
            v = (
                v
                + (spring * self.impulse[t] if self.fast else spring)
                + torch.where(self.change == t, self.consequence, 0.0)
            )
        y = x + (v * self.periods[t] if self.fast else v)
        v = torch.where(y.abs() > 1.6, -0.4 * v, v)
        x = y.clamp(-1.6, 1.6)
        seen = torch.lerp(state[0], x, self.sample) if self.variety >= 2 else x
        residual = seen - goal
        if self.utility is not None:
            residual = residual - self.utility[t]
        d2 = (residual**2).sum(1, keepdim=True) / self.scale.square()
        reward = 2 / (1 + d2) - 1
        if self.variety:
            reward = torch.where(self.curve, 1 - 2 * torch.tanh((d2 + 1e-6).sqrt()), reward)
        if self.variety == 4:
            reward = torch.where(self.near, 1 - 2 * torch.tanh(0.5 * d2), reward)
        if self.variety >= 2:
            return (x, v, drive, u, goal, direction), reward * self.report
        return (x, v, drive, u, goal), reward
