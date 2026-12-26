"""Training-only return credit through a replay of the controller's own packets."""

import torch

MODES = ("plain", "early", "later", "uniform")


class CreditWindow:
    """Build once outside graph capture. Each packed fit has one timing rule."""

    def __init__(self, lessons, batch, device, *, modes):
        if not lessons or len(modes) != len(lessons) or any(mode not in MODES for mode in modes):
            raise ValueError("Choose one event credit mode per fit")
        if type(batch) is not int or batch < 2 or batch % 2:
            raise ValueError("Event credit requires paired lives")
        # Host-side settings only. Priority and return timing still act on the original loss.
        incompatible = (
            "refresh",
            "power",
            "smooth",
            "packet",
            "wrong_history",
            "prefix",
            "differential",
            "teacher",
            "jitter",
            "imitate",
            "recovery",
            "replay",
        )
        if any(getattr(row, key) for row in lessons for key in incompatible):
            raise ValueError("Use event credit only with reward and the learner's own commands")
        self.groups, self.batch = len(modes), batch
        rows = torch.tensor([MODES.index(mode) for mode in modes], device=device)
        self.mode = rows.repeat_interleave(batch)[:, None]

    def weights(self, env, steps):
        """[tick, packed life, 1]. A negative relative onset can still earn credit."""
        clock = getattr(env, "_switch_at", None)
        if type(steps) is not int or steps <= 0 or steps > len(env.commands):
            raise ValueError("Expected a complete control window")
        if clock is None or clock.shape != self.mode.shape or clock.device != self.mode.device:
            raise ValueError("Expected a translated switch clock for each packed life")
        offset = torch.arange(steps, device=clock.device)[:, None, None] - clock
        early = (self.mode == 1) & (offset >= 3) & (offset < 13)
        later = (self.mode == 2) & (offset >= 13) & (offset < 23)
        spread = (self.mode == 3) & (clock >= 0) & (clock < steps)
        return (early | later).to(env.u) + spread.to(env.u) * (10.0 / steps)

    def counts(self, weights):
        """[fit, life, metric] with positions, added weight and weighted return horizon."""
        remaining = torch.arange(len(weights), 0, -1, device=weights.device)[:, None, None]
        positions = (weights != 0).sum(0)
        totals = torch.cat((positions, weights.sum(0), (weights * remaining).sum(0)), -1)
        return totals.reshape(self.groups, self.batch, 3)

    @staticmethod
    def replay(net, memory, packet, command, weight):
        """Insert before the command hooks so both branches receive the same bounded adjoint."""
        memory, votes = net(memory, *(x.detach() for x in packet))
        motor = net.motor(votes)
        return memory, command + weight * (motor - motor.detach())
