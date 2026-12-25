"""Extend ordinary physical practice across consecutive optimizer updates."""

from copy import copy

import torch

from .practice import Practice

# These are events, not new body parameters. Keep the original sensor map,
# stabilization category, action delay, price and fixed half-interval clock.
EVENTS = {
    "switched",
    "target",
    "drift",
    "change",
    "reversal_mask",
    "consequence",
    "occlusion",
    "length",
    "commands",
    "noise",
    "utility",
    "draws",
}


def check_layouts(cfg):
    sizes = cfg.batches()
    if (
        cfg.fast != 1
        or cfg.updates % 8
        or len(sizes) % 8
        or any(size != ((8, 2, 12) if j % 8 < 4 else sizes[j - j % 4]) for j, size in enumerate(sizes))
    ):
        raise ValueError("Expected groups of four rig windows then four windows on one ordinary layout")


class OrdinaryWindow(Practice):
    """Draw fresh events while the same body, wiring and latent task continue."""

    def __init__(self, cfg, previous):
        def offset_start(eligible, before):
            # Sample eligibility once per life. Each subsequent transition
            # starts at the last hidden offset, even when the visible goal moves.
            self.eligible = eligible if previous is None else previous.eligible
            return self.eligible, before if previous is None else previous.utility[-1]

        super().__init__(
            cfg.batch,
            cfg.steps,
            cfg.sensors,
            cfg.motors,
            "cpu",
            variety=cfg.variety,
            fast=cfg.fast,
            stabilize=None if previous is None else previous.near,
            offset_start=offset_start,
        )
        # Reserve even the unused price draw. This preserves the exploration
        # and packet-delivery tapes of the corresponding single-window job.
        self.price = torch.rand_like(self.elapsed)
        self.draws = torch.rand(cfg.steps // 2, cfg.batch, 2, device="cpu")
        if previous is not None:
            for name, value in vars(previous).items():
                if name not in EVENTS:
                    setattr(self, name, value)
            # Practice.step reverses force within a window. Compose that sign
            # into the next motor map. The command in flight stays unmodified.
            flipped = previous.reversed_motors(cfg.steps - 1)
            self.axes = torch.where(flipped[:, None, :], -previous.axes, previous.axes)

    def following(self, entry):
        """Reflect drift only where continuing the old goal would leave the arena."""
        env = copy(self)
        if entry is not None:
            env.goal = entry.world[4]
        outside = (env.goal + 0.5 * len(env.noise) * env.drift).abs() > 1.6
        env.drift = torch.where(outside, -env.drift, env.drift)
        return env
