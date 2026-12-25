"""Vectorize the frozen Round 9 predictor for generation and synthetic tests.

Requires the optional training environment. The independent single-body
controller uses only NumPy. Both paths are checked on the same history.
"""

import numpy as np
import torch

from ...transfer.model import SCALE
from ..adaptation import model, training
from ..attention import accelerated
from .spec import PAST, WIDTH


class BatchAgent:
    def __init__(self, net, now, motors, device):
        self.device = device
        self.weights = [self.tensor(x.copy()) for x in net.weights]
        self.eyes = tuple(self.tensor(np.eye(k)) for k in (8, 16))
        self.recipe = model.CASES["matched"]._replace(features=getattr(net, "kind", "plain"))
        self.sensors = now.shape[1]
        self.now = self.tensor(now.copy())
        self.past = self.tensor(np.zeros((len(now), 8, self.sensors + motors)))
        self.memory = self.tensor(np.zeros((len(now), 18, self.sensors + 2)))
        self.history = np.zeros((len(now), PAST, 8))
        self.rows = torch.arange(len(now), device=device)

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float64, device=self.device)

    def forecast(self, proposals):
        n, k, _ = proposals.shape
        self.actions = self.tensor(proposals)
        actions = self.actions.flatten(0, 1)
        past = self.past.repeat_interleave(k, dim=0)
        valid = self.memory[:, -8:, -1].repeat_interleave(k, dim=0)
        first = accelerated.predict(past, actions, valid, self.weights, "attention")
        frame = torch.cat((actions, first.clamp(-4, 4)), dim=1)
        updated = torch.cat((past[:, 1:], frame[:, None]), dim=1)
        mask = torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), dim=1)
        second = accelerated.predict(updated, actions, mask, self.weights, "attention")
        self.first = self.now[:, None] + SCALE * first.view(n, k, -1)
        endpoints = torch.stack((self.first, self.first + SCALE * second.view(n, k, -1)), dim=2)
        readings = torch.cat((self.memory[..., :-2], endpoints.flatten(1, 2)), dim=1)
        p, x = training.features(readings, self.past, self.weights, self.recipe.features)
        self.fit, _ = training.calibrate(x[:, :18], p[:, :18], self.memory, self.eyes, self.recipe)
        c = training.apply_fit(x[:, 18:], p[:, 18:], self.fit)
        self.menu = np.zeros((n, max(k, WIDTH), 5))
        self.menu[:, :k, 0] = 1
        self.menu[:, :k, 1:] = torch.cat((p[:, 18:].reshape(n, k, 2), c.reshape(n, k, 2)), dim=-1).cpu().numpy()
        return self.menu

    def observe(self, indices, readings, reported):
        """The old fit must be evaluated before appending the completed outcome."""
        after = self.tensor(readings)
        picked = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        forecast = self.first[self.rows, picked]
        p, design = training.features(after[:, None], self.past, self.weights, self.recipe.features)
        c = training.apply_fit(design, p, self.fit)
        errors = torch.cat(
            (
                p,
                c,
                (forecast - after).square().mean(-1, keepdim=True).sqrt(),
                (forecast - self.now).square().mean(-1, keepdim=True).sqrt(),
            ),
            dim=-1,
        )
        self.history[:, :-1] = self.history[:, 1:]
        self.history[:, -1, 0] = 1
        self.history[:, -1, 1] = reported
        self.history[:, -1, 2:4] = self.menu[np.arange(len(indices)), indices, 1::2]
        self.history[:, -1, 4:] = errors.cpu().numpy()
        command = self.actions[self.rows, picked]
        frame = torch.cat((command, ((after - self.now) / SCALE).clamp(-4, 4)), dim=-1)
        self.past = torch.cat((self.past[:, 1:], frame[:, None]), dim=1)
        record = torch.cat((after, self.tensor(reported)[:, None], torch.ones_like(after[:, :1])), dim=1)
        self.memory = torch.cat((self.memory[:, 1:], record[:, None]), dim=1)
        self.now = after
