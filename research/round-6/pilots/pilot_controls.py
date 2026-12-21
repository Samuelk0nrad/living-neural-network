"""Historical readout experiments, isolated from the deployed controllers."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np

from lab.continual import balanced, core, goals, rank_training, worlds
from lab.continual.plasticity import GradientAdam


def features(prior, reward, valid, recipe, *, policy):
    """The two studies used slightly different correlation regularizers."""
    n = np.maximum(valid.sum(-1), 1)

    def center(x):
        return valid * (x - ((x * valid).sum(-1) / n)[..., None])

    x, y = center(prior), center(reward)
    xx, yy, xy = (x * x).sum(-1), (y * y).sum(-1), (x * y).sum(-1)
    eps = 1e-4 if policy else 1e-6
    corr = xy / np.sqrt((xx + eps) * (yy + eps))
    slope = np.tanh(xy / (xx + 0.001))
    columns = [np.ones_like(n)]
    if recipe in ("corr", "slope"):
        columns.append(corr if recipe == "corr" else slope)
    elif policy:
        columns.extend((slope, corr, (xx - yy) / (xx + yy + 0.001)))
        if recipe == "level":
            level = ((reward - prior) * valid).sum(-1) / n
            columns.extend((np.tanh(3 * level), np.tanh(3 * abs(level))))
    else:
        columns.extend((corr, 2 * xy / (xx + yy + 0.001), slope, np.sqrt(xx / n), np.sqrt(yy / n)))
        if recipe == "error":
            columns.extend(
                (np.mean(abs(reward - prior) * valid, -1), (valid * prior).sum(-1) / n, (valid * reward).sum(-1) / n)
            )
    return np.stack(columns, axis=-1)


def sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def forecasts(model, past, memory, now, commands):
    """Separate the prior and the feature-dependent adjustment on each two-step forecast."""
    n, choices, motors = commands.shape
    gain, _ = model._gain(past, now.shape[1])
    codes, alpha, saved = model._fit(memory, gain[:, None])
    repeated = commands.reshape(-1, 1, motors).repeat(2, axis=1)
    delta = model.dynamics.rollout(past.repeat(choices, axis=0), repeated)
    readings = now[:, None] + delta.cumsum(1).reshape(n, 2 * choices, -1)
    base, _, scaled, _ = model._features(readings, gain[:, None])
    flat = scaled.reshape(n, 2 * choices, -1)
    change = np.matvec(flat, (alpha[:, None] @ codes)[:, 0]) / np.sqrt(flat.shape[-1])
    return saved[-2], base, change


def contrasts(model, init, layout, recipe):
    # This offset seeds synthetic examples only. It does not select body trials.
    packed, actions, target = rank_training.dataset(init + 9_000_000, layout, 512, 8)
    motors = actions.shape[-1]
    split = motors + target.shape[-1] - 1
    memory = packed[:, :-1, split:]
    prior, base, correction = forecasts(model, packed[:, :-1, :split], memory, packed[:, -1, motors:split], actions)
    design = features(prior, memory[:, :, -2], memory[:, :, -1], recipe, policy=False)
    signs = np.array([0.5, 0.5, -0.5, -0.5])
    return design, base @ signs, correction @ signs, target[..., -1].reshape(-1, 4) @ signs


def supervised(model, init, recipe, loss):
    sets = [contrasts(model, init, layout, recipe) for layout in range(4)]
    x, base, change, y = (np.concatenate(part) for part in zip(*sets, strict=True))
    scale = np.sqrt(np.mean(x * x, axis=0) + 0.0001)
    x = x / scale
    weights = np.zeros(x.shape[-1])
    optimizer = GradientAdam(SimpleNamespace(weights=[weights]), 0.1)
    for _ in range(160):
        a = sigmoid(x @ weights)
        prediction = base + a * change
        if loss == "label":
            prefer_base = (abs(base - y) <= abs(base + change - y)).astype(float)
            grad = (prefer_base - 1 + a) / (a * (1 - a) + 1e-10)
            term = a * (1 - a) * grad
        else:
            grad = prediction - y
            if loss in ("win", "sign"):
                grad = 0.5 * (1 + np.tanh(25 * prediction)) - (y > 0)
                if loss == "sign":
                    grad *= abs(y)
            term = a * (1 - a) * change * grad
        optimizer.step([x.T @ term / len(x)])
    return weights / scale


def returns(model, rng, theta, recipe, family, shape):
    """Twelve controllers see matched goals, bodies and random candidates."""
    s, m = shape
    p, n = len(theta), 12
    world = worlds.Batch(rng, n, family=family, sensors=s, motors=m)
    copies = [deepcopy(world) for _ in range(p)]
    target = rng.uniform(-0.6, 0.6, (n, 2))
    target[: n // 2] = 0
    rng.normal(size=(48, n))  # The pilot drew sensor noise even with its multiplier set to zero.
    theta = theta.repeat(n, axis=0)
    target = np.tile(target, (p, 1))
    past = np.zeros((p * n, model.history, m + s))
    memory = np.zeros((p * n, model.history, s + 2))
    now = np.tile(world.observation, (p, 1))
    rewards = np.empty((48, p, n))
    for t in range(48):
        action = np.tile(rng.uniform(-1, 1, (n, m)), (p, 1))
        explore = rng.random(n) < 0.15
        if t >= 8:
            draws = rng.uniform(-1, 1, (n, 6, m))
            choices = np.tile(np.concatenate((np.zeros((n, 1, m)), draws, -draws), axis=1), (p, 1, 1))
            prior, base, change = forecasts(model, past, memory, now, choices)
            design = features(prior, memory[:, :, -2], memory[:, :, -1], recipe, policy=True)
            a = sigmoid((design * theta).sum(-1))
            scores = (base + change * a[:, None]).reshape(p * n, 13, 2).sum(-1)
            best = choices[np.arange(n * p), scores.argmax(-1)]
            action = np.where(np.tile(explore, p)[:, None], action, best)
        for body, command in zip(copies, action.reshape(p, n, m), strict=True):
            body.step(command)
        after = np.concatenate([body.observation for body in copies])
        reward = goals._score(after, target)
        rewards[t] = reward.reshape(p, n)
        past = core.advance(past, action, after - now)
        memory[:, :-1] = memory[:, 1:]
        memory[:, -1, :s] = after
        memory[:, -1, -2] = reward
        memory[:, -1, -1] = 1
        now = after
    return rewards[8:].mean((0, 2))


def reinforce(model, init, recipe):
    rng = np.random.default_rng([init, 1532])
    shapes = ((2, 2), (4, 3), (5, 2), (6, 2))
    size = {"slope": 2, "corr": 2, "ratio": 4, "level": 6}[recipe]
    mean, std = np.zeros(size), np.full(size, 2.5)
    for i in range(16):
        z = rng.normal(size=(6, size))
        theta = mean + std * np.concatenate((z, -z))
        trials = np.random.default_rng([init, 1548, i])
        score = returns(model, trials, theta, recipe, worlds.FAMILIES[i % 4], shapes[(i + i // 4) % 4])
        best = theta[np.argsort(-score, kind="stable")[:4]]
        mean = mean * 0.35 + best.mean(0) * 0.65
        std = np.maximum(0.35, std * 0.35 + best.std(0) * 0.65)
    return mean


class Pilot(balanced.BalancedProbe):
    """Temporary readout experiments used only in the pilot replay."""

    def configure(self, init, lane, case):
        self.case = case
        self.policy = lane == "reinforce"
        self.theta = None
        if lane == "response":
            if case == "p0.02":
                self.penalty = 0.02
        else:
            self.recipe, loss = case.split("_")
            self.theta = (
                reinforce(self, init, self.recipe) if self.policy else supervised(self, init, self.recipe, loss)
            )

    def adjust(self, memory, past=None):
        w, bias, gain = super().adjust(memory, past)
        valid = memory[:, -1]
        if self.theta is not None:
            prior, _, scaled, _ = self._features(memory[:, :-2], gain)
            design = features(prior, memory[:, -2], valid, self.recipe, policy=self.policy)
            a = sigmoid((design * self.theta).sum(-1) if self.policy else design @ self.theta)
            flat = scaled.reshape(len(scaled), -1)
            offset = (1 - a) * ((valid @ flat) @ w) / (np.sqrt(flat.shape[-1]) * max(1, valid.sum()))
            return a * w, float(bias + offset), gain

        measured = memory[valid.astype(bool)]
        if len(measured) < 2:
            return w, bias, gain
        prior, _, scaled, _ = self._features(measured[:, :-2], gain)
        flat = scaled.reshape(len(scaled), -1)
        change = (flat / np.sqrt(flat.shape[1])) @ w
        x, y = prior - prior.mean(), measured[:, -2] - measured[:, -2].mean()
        slope = (x @ y) / (x @ x + 0.001)
        if self.case == "geometry":
            a = np.clip(1 - (x @ y) / (np.sqrt((x @ x) * (y @ y)) + 0.0001), 0, 2)
        elif self.case == "project":
            z = change - change.mean()
            a = np.clip((z @ (y - x)) / (z @ z + 0.001), 0, 2)
        elif self.case == "triple":
            a = np.clip(1 - slope * 1.5, 0, 3)
        else:
            a = np.clip(1 - slope, 0, 2 if self.case == "double" else 1)
        return w * a, float(bias + (1 - a) * np.mean(change)), gain
