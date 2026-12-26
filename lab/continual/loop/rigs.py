"""Training data for coupled force and torque, with anonymous ports and variable lag.

No evaluation body, scripted controller, hidden goal or simulator state is imported
into the policy. Only the physical process, sensor packet and scalar reward change.
"""

import torch

from . import changing_motors, coverage, online, ordinary_life
from .practice import Practice


class Rig:
    """Two off-centre drives redirect their common force by changing orientation."""

    variety = 4
    fast = 1.0
    attached = False
    reward_offset = None

    def gate(self, hit, rest):
        """A numerical audit may record or replay the discrete contact decisions."""
        return hit

    def __init__(self, batch, steps, *, lag):
        def draw(lo, hi, width=1):
            return lo + (hi - lo) * torch.rand(batch, width)

        def signs(width):
            return torch.where(torch.rand(batch, width) < 0.5, -1.0, 1.0)

        self.steps = steps
        self.u = torch.zeros(batch, 2)
        self.elapsed = torch.ones(batch, 1)
        self.price = torch.rand(batch, 1)
        self.gravity = draw(5.5, 13)
        self.lift = draw(0.65, 1.05) * self.gravity
        self.balance = draw(-0.06, 0.06)
        self.turn = draw(3.0, 4.7).exp() * signs(1)
        self.drag = draw(0.03, 0.9)
        self.spin_drag = draw(0, 3.2)
        self.flip = signs(2)
        self.half_width = draw(1.7, 3.2)
        self.half_height = draw(1.25, 2.1)
        self.max_angle = draw(1.0, 1.55)
        self.rest = draw(12, 33).floor()
        self.scale = draw(0.5, 1.05)
        # World coordinates are relative to the rig's own launch site.
        self.region = torch.cat((self.half_width, self.half_height), dim=1)
        self.calibration = signs(8) * draw(0.6, 1.5, 8)
        self.order = torch.rand(batch, 8).argsort(1)
        # Half immediate, a quarter one full interval late, and the rest partial.
        tick = draw(0, 12).floor()
        self.lag = (tick - 5).clamp(0, 4) if lag else torch.zeros_like(tick)
        self.prev_goal = None

    def window(self):
        """Draw exogenous inputs even when the candidate fresh start will be ignored."""
        b, n = len(self.u), self.steps

        def symmetric(width):
            return torch.rand(b, width) * 2 - 1

        fresh = (torch.rand(b, 1) < 0.5).float()
        self.position = fresh * symmetric(2) * self.region * 0.68
        self.velocity = fresh * symmetric(2) * 1.15
        self.angle = fresh * symmetric(1) * 0.46
        self.spin = fresh * symmetric(1) * 1.8
        target = symmetric(2) * self.region * 0.62
        self.goal = target if self.prev_goal is None else self.prev_goal
        self.other = symmetric(2) * self.region * 0.62
        self.switch = torch.where(torch.rand(b, 1) < 0.42, ((torch.rand(b, 1) * 0.7 + 0.15) * n).floor(), -1.0)
        self.prev_goal = torch.where(self.switch >= 0, self.other, self.goal)
        self.noise = 2 * torch.rand(n, b, 2) - 1
        self.commands = 2 * torch.rand(n, b, 2) - 1
        self.draws = torch.rand(n // 2, b, 2)

    def start(self):
        return self.position, self.velocity, self.angle, self.spin, torch.zeros_like(self.angle), self.goal, self.u

    @staticmethod
    def packet_active(state):
        return state[4][:, 0] == 0  # No remaining downtime.

    def observe(self, state, t=0, *, clean=False):
        pos, velocity, angle, spin, _, goal, _ = state
        measurements = torch.cat(
            (angle.cos(), angle.sin(), 0.2 * spin, velocity / 3, (pos[:, 1:] + self.half_height) / 3, (goal - pos) / 2),
            dim=1,
        )
        return (measurements * self.calibration).gather(1, self.order)

    @staticmethod
    def issued(u, t):
        return u

    @staticmethod
    def feedback(reward, t):
        return reward

    def forces(self, u):
        left, right = ((1 + self.flip * u) * 0.5).unbind(1)
        left = left[:, None] * (1 + self.balance)
        right = right[:, None] * (1 - self.balance)
        return self.lift * (left + right), self.turn * (left - right)

    def accelerations(self, v, a, w, lift, torque):
        accel = torch.cat((lift * a.sin(), lift * a.cos() - self.gravity), dim=1)
        return accel - self.drag * v, torque - self.spin_drag * w

    def angle_hit(self, a):
        return a.abs() > self.max_angle

    def step(self, state, u, t, *, wait=None):
        """Integrate 40 ms. A delayed command stays in the queue across windows."""
        p, v, a, w, rest, goal, pending = state
        target = torch.where(self.switch == t, self.other, goal)
        rewarded = target if self.reward_offset is None else target + self.reward_offset
        hit = torch.zeros_like(rest, dtype=torch.bool)
        reward = 0.0
        old_force, old_twist = self.forces(pending)
        force, twist = self.forces(u)
        for k in range(4):
            previous = self.lag > k
            lift = torch.where(previous, old_force, force)
            torque = torch.where(previous, old_twist, twist)
            dv, dw = self.accelerations(v, a, w, lift, torque)
            v = v + 0.01 * dv
            p = p + 0.01 * v
            w = w + 0.01 * dw
            a = a + 0.01 * w
            if k % 2:
                hit = hit | (p.abs() > self.region).any(dim=1, keepdim=True) | self.angle_hit(a)
                hit = self.gate(hit, rest)
                distance = ((p - rewarded).square().sum(1, keepdim=True) + 1e-6).sqrt()
                reward = reward + 0.5 * torch.where(hit, -1.0, 1.0 - 2.0 * torch.tanh(distance / self.scale))

        stopped = rest > 0
        relaunch = rest == 1
        remaining = torch.where(stopped, rest - 1, torch.where(hit, self.rest, 0.0))

        def advance(x, initial):
            if self.attached:
                # The fallen position remains observable until relaunch. Its effect on
                # later actions through the controller's memory can still be learned.
                return torch.where(relaunch, 0.0, torch.where(stopped, initial, x))
            # A contact ends this smooth trajectory. A launch is independent
            # of the preceding velocity. The controller still sees the fall.
            moved = torch.where(hit, x.detach(), x)
            return torch.where(relaunch, 0.0, torch.where(stopped, initial.detach(), moved))

        updated = tuple(advance(x, y) for x, y in zip((p, v, a, w), state[:4], strict=True))
        return (*updated, remaining, target, u), torch.where(stopped, -1.0, reward)


def boundary(entry, case):
    """Stop gradient across updates. Intervene on history only in the Clear control."""
    if entry is None or case == "fresh":
        return None
    world = tuple(x.detach() for x in entry.world)
    state = online.Boundary(world, *(x.detach() for x in entry[1:]))
    return state._replace(h=torch.zeros_like(state.h)) if case == "clear" else state


class Windows:
    """Generate the same world and event draws per fit, including after resumption."""

    def __init__(self, net, cfg, setting, *, parent=None):
        self.net, self.cfg = net, cfg
        self.case = setting["case"]
        if setting != coverage.setting(self.case) or cfg.clock != "online" or cfg.variety != 12:
            raise ValueError("Unexpected coverage continuation")
        self.attached = setting.get("attached", False)
        self.treatment = self.case if self.case in (*coverage.CHANGES, *coverage.PILOT) else None
        self.continuing = "ordinary_windows" in setting
        if self.continuing:
            ordinary_life.check_layouts(cfg)
            self.ordinary = None
        if self.treatment:
            self.case = "lag"
        self.case = coverage.ATTACHED.get(self.case, self.case)
        self.strength = setting.get("preserve", 0.0)
        if bool(self.strength) != (parent is not None):
            raise ValueError("Retention requires exactly one frozen reference during training")
        self.parent = parent
        self.rig, self.entry, self.last = None, None, None

    def _mechanism(self, j):
        if self.case not in ("twin", "swing", "varied"):
            return Rig
        from .mechanisms import Swing, Twin

        if self.case == "varied":
            # Balance each group of four lives without drawing extra random numbers.
            return (Rig, Twin, Rig, Swing)[(j // 8) % 4]
        return Twin if self.case == "twin" else Swing

    def draw(self, j):
        env, entry = self._draw(j)
        self.step_cfg = (
            changing_motors.modify(env, self.cfg, self.treatment, j, rig=env is self.rig)
            if self.treatment
            else self.cfg
        )
        return env, entry

    def _draw(self, j):
        cfg = self.cfg
        harder = self.case != "familiar" and (j % 8 < 4 or self.case == "focus")
        # A distinct random stream per window keeps the ordinary jobs identical
        # even when another condition needs additional draws. No CUDA access.
        torch.random.default_generator.manual_seed(100000 * cfg.stream + j)
        if not harder:
            if self.continuing:
                if j % 4 == 0:
                    self.ordinary = self.entry = None
                elif self.last != j - 1 or self.ordinary is None:
                    raise ValueError("Missing previous ordinary window")
                self.ordinary = ordinary_life.OrdinaryWindow(cfg, self.ordinary)
                self.last = j
                return self.ordinary, self.entry
            return Practice(
                cfg.batch, cfg.steps, cfg.sensors, cfg.motors, "cpu", variety=cfg.variety, fast=cfg.fast
            ), None
        if (cfg.sensors, cfg.motors) != (8, 2):
            raise ValueError("Incompatible rig layout")
        if j % 4 == 0:
            self.rig = self._mechanism(j)(cfg.batch, cfg.steps, lag=self.case in ("lag", "focus", *coverage.FOLLOWUP))
            self.rig.attached = self.attached
            self.entry = None
        elif self.last != j - 1 or self.rig is None:
            raise ValueError("Missing previous coverage window")
        self.rig.window()
        self.last = j
        return self.rig, self.entry

    def __call__(self, j):
        self.net.zero_grad(set_to_none=False)
        env, entry = self.draw(j)
        if env is self.rig or self.continuing:
            if env is not self.rig:
                env = env.following(entry)
            keep = []
            loss, stats, _, _ = online.trajectory(
                self.net, env, self.step_cfg, price=env.price, draws=env.draws, entry=entry, record=keep.append
            )
            self.entry = boundary(keep[0], self.case) if j % 4 != 3 else None
        elif self.strength:
            from .preserve import live

            loss, stats = live(self.net, self.parent, env, self.cfg, self.strength)
        else:
            loss, stats = online.live(self.net, env, self.cfg)
        loss.backward()
        return stats
