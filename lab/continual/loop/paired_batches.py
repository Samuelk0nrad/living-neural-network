"""Change the order of Lag practice without changing its worlds, rows or readout."""

from copy import copy

import torch

from . import online, rigs
from .practice_order import windows

ORDERS = {"reversed": (4, 5, 6, 7, 0, 1, 2, 3), "alternating": (0, 4, 1, 5, 2, 6, 3, 7)}
HALVES = ("split", "blended")
# These fields start with a time axis. Other tensors, including the 3-D
# motor axes, start with a batch axis. Time and batch can have equal lengths.
TIMED = {"noise", "commands", "draws", "periods", "retention", "responses", "impulse", "utility"}


def _half(env, side):
    """Keep row order in every measurement, physical parameter and event tape."""
    data = copy(env)
    size = len(env.u) // 2
    for name, value in vars(env).items():
        if torch.is_tensor(value):
            axis = int(name in TIMED)
            if value.size(axis) != 2 * size:
                raise ValueError(f"Unknown batch dimension for {name}")
            setattr(data, name, value.narrow(axis, side * size, size))
    if hasattr(env, "batch"):
        data.batch = size
    return data


class PairedBatches:
    """One callable shared by all layouts. Each call leaves one gradient for AdamW.

    The trainer supplies optimizer positions, including on resume. The original
    Lag draw indices still determine the layouts and random seeds.
    """

    def __init__(self, net, recipe, case):
        sizes = recipe.batches()
        if (
            case not in (*ORDERS, *HALVES)
            or recipe.updates % 8
            or len(sizes) % 8
            or any(size != (8, 2, 12) for j, size in enumerate(sizes) if j % 8 < 4)
            or (case in HALVES and recipe.batch % 2)
        ):
            raise ValueError("Expected complete Lag groups and equal halves for split or blended practice")
        self.net = net
        self.case = case
        self.batches = windows(net, recipe)
        self.updates = recipe.updates
        self.next_step = None
        self.entries = [None, None]
        self.pair = None

    def __call__(self, j):
        base = j - j % 8
        expected = base if self.next_step is None else self.next_step
        if not 0 <= j < self.updates or j != expected:
            raise ValueError("Resume at an eight-update boundary and run consecutive steps")
        if self.case in HALVES:
            stats = self._combine(base + (j % 8) // 2, j % 2)
        else:
            draw = base + ORDERS[self.case][j % 8]
            stats = self.batches[draw % len(self.batches)](draw)
        self.next_step = j + 1
        return stats

    def _draw(self, draw):
        # Draw full tapes before splitting. In ordinary practice trajectory()
        # draws these two tensors just after constructing the environment.
        batch = self.batches[draw % len(self.batches)]
        env, _ = batch.draw(draw)
        if env is batch.rig:
            price, tape = env.price, env.draws
        else:
            price = torch.rand_like(env.elapsed)
            tape = torch.rand(batch.cfg.steps // 2, len(env.u), 2, device=env.u.device)
        return draw, batch.cfg, env, price.chunk(2), tape.chunk(2, dim=1)

    def _part(self, window, side):
        draw, cfg, env, prices, tapes = window
        flight = draw % 8 < 4
        keep = []
        loss, stats, _, _ = online.trajectory(
            self.net,
            _half(env, side),
            cfg,
            price=prices[side],
            draws=tapes[side],
            entry=self.entries[side] if flight else None,
            record=keep.append if flight else None,
        )
        if flight:
            self.entries[side] = rigs.boundary(keep[0], "lag") if draw % 4 != 3 else None
        return loss, stats

    def _combine(self, draw, step):
        self.net.zero_grad(set_to_none=False)
        if self.case == "split":
            # Alternating order, using the same two matrix shapes as Blended.
            window = self._draw(draw + 4 * step)
            a, metrics_a = self._part(window, 0)
            b, metrics_b = self._part(window, 1)
        else:
            if step == 0:
                self.pair = self._draw(draw), self._draw(draw + 4)
            a, metrics_a = self._part(self.pair[0], step)
            b, metrics_b = self._part(self.pair[1], step)
            if step:
                self.pair = None
        # Half-weight the two means before backward. Both recipes keep the
        # full batch size for the per-row derivative limit inside trajectory().
        ((a + b) * 0.5).backward()
        return (metrics_a + metrics_b) * 0.5
