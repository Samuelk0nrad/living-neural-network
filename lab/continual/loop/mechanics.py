"""Additional training data for one controller. No native simulators or demonstrations.

Each life draws a system of driven, damped coordinates. A hidden load,
actuator trim and imperfect wiring can destabilize it. An otherwise identical
control distribution removes interactions between the coordinates. Neither the
number of coordinates nor any coefficient is delivered to the recurrent cell.
"""

import torch


class Mechanism:
    def __init__(self, batch, steps, sensors, motors, device, *, variety, fast):
        if variety not in (8, 9) or fast != 1.0 or sensors < 2:
            raise ValueError("Mechanism batches use pairs of 40 ms intervals")
        self.batch = batch
        self.fast = fast
        self.variety = variety
        self.sensors = sensors
        n = min(sensors, max(2, motors + 1))

        def rand(*shape, lo=0.0, hi=1.0):
            return lo + (hi - lo) * torch.rand((batch, *shape), device=device)

        def signed(*shape):
            return rand(*shape, lo=-1.0, hi=1.0)

        self.elapsed = torch.ones(batch, 1, device=device)
        self.price = torch.zeros_like(self.elapsed)
        self.u = torch.zeros(batch, motors, device=device)
        self.noise = 2 * torch.rand(steps, batch, motors, device=device) - 1
        self.commands = 2 * torch.rand(steps, batch, motors, device=device) - 1
        self.sign = signed(sensors).sign()
        self.wires = signed(n, motors)
        self.wires = self.wires / self.wires.norm(dim=-1, keepdim=True).clamp(min=0.1)
        self.bias = signed(motors) * rand(1, hi=0.52)
        self.response = rand(1, lo=0.28, hi=0.95)
        self.gain = rand(n, lo=0.014, hi=0.082)
        self.decay = rand(n, lo=0.78, hi=0.998)
        self.spring = rand(n, lo=-0.025, hi=0.018)
        self.cross = signed(n, n) * (1.0 - torch.eye(n, device=device)[None])
        self.cross = self.cross * rand(1, 1, hi=0.045) / (n - 1) ** 0.5
        if variety == 9:
            self.cross = self.cross * 0.0
        self.delay = (rand(1) < 0.45).float() + (rand(1) < 0.18).float()
        self.sign_change = torch.where(rand(1) < 0.18, rand(1, lo=0.25, hi=0.75).mul(steps).floor(), -1.0)
        self.pulse = rand(1, lo=0.2, hi=0.7).mul(steps).floor()
        self.shock = signed(n) * rand(1, hi=0.15)
        self.initial = signed(n) * rand(1, hi=0.20)
        self.target = signed(n) * rand(1, hi=0.55) * (rand(n) < 0.58)
        self.radius = rand(n, lo=0.32, hi=1.0)
        self.speed = rand(1, lo=1.0, hi=4.0)
        self.scale = rand(sensors, lo=0.36, hi=1.45)
        # Expose signed target displacement alongside random velocity,
        # position, periodic and weakly informative measurements.
        k = sensors - n
        self.velocity = rand(n, lo=1.0, hi=8.0)
        self.view = rand(4 * n).argsort(1)[:, : min(k, 4 * n)]
        self.phase = signed(n)
        self.extra = signed(max(0, k - 4 * n), n) / n**0.5

    def start(self):
        return self.initial, torch.zeros_like(self.initial), self.u, self.u, self.u

    def observe(self, state, t=0, *, clean=False):
        x, v = state[:2]
        channels = torch.cat((v * self.velocity, x, x.cos(), (x + self.phase).sin()), 1)
        extra = channels.gather(1, self.view)
        if self.extra.shape[1]:
            extra = torch.cat((extra, (self.extra * x[:, None]).sum(2).cos()), 1)
        return torch.cat((self.target - x, extra), 1) * self.scale * self.sign

    def issued(self, u, t):
        return u

    def feedback(self, r, t):
        return r

    def step(self, state, u, t, *, wait=None):
        x, v, drive, one, two = state
        selected = torch.where(self.delay == 0, u, torch.where(self.delay == 1, one, two))
        force = torch.where((self.sign_change >= 0) & (self.sign_change <= t), -selected, selected)
        drive = torch.lerp(drive, force, self.response)
        acceleration = (self.wires * (drive - self.bias)[:, None]).sum(2) * self.gain
        acceleration = acceleration + self.spring * x + (self.cross * x.sin()[:, None]).sum(2)
        v = self.decay * v + acceleration + torch.where(self.pulse == t, self.shock, 0.0)
        reached = x + 0.5 * v
        v = torch.where(reached.abs() > 2.0, -0.3 * v, v)
        x = reached.clamp(-2.0, 2.0)
        loss = (((x - self.target) / self.radius).square() + (self.speed * v).square()).mean(1, keepdim=True)
        return (x, v, drive, u, one), 2.0 / (1.0 + loss) - 1.0
