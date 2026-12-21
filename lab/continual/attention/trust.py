"""Weight the real observations in the existing reward fit. No new action head."""

import json
from pathlib import Path

import numpy as np

from .. import (
    adaptive_reward,
    context_learning,
    demo,
    file_trials,
    scale_current,
    selection,
)

FOLDER = file_trials.FOLDER.with_name("round-7")
CACHE = scale_current.REFERENCE.parents[1] / "r7"
REFERENCE = ("fixed8", "adaptive")
LEARNED = {
    # Temporal mixing, history length and variable training goals.
    "age": ("age", 18, True),
    "local": ("local", 18, True),
    "attention": ("attention", 18, True),
    "short": ("attention", 8, True),
    "stationary": ("attention", 18, False),
}
CASES = (*REFERENCE, "fixed18", *LEARNED)
INPUTS = 9
WIDTH = 12
HEADS = 2
PENALTY = 0.001


def base_file(init, folder=scale_current.REFERENCE):
    """Use a verified base network. A fresh checkout can regenerate these from seed."""
    path = folder / f"ends-4-{init}.npz"
    checks = json.loads(scale_current.SOURCE.read_text())["runs"]
    hashes = {r["init"]: r["sha256"] for r in checks if r["case"] == scale_current.DEFAULT}
    if init not in hashes or file_trials.fingerprint(path) != hashes[init]:
        raise ValueError("Unexpected base checkpoint")
    return path


def initialize(seed, case):
    mode, length, _ = LEARNED[case]
    if mode == "age":
        return {"age": np.zeros(length)}
    rng = np.random.default_rng([seed, 7301])

    def matrix(a, b):
        return rng.normal(size=(a, b)) / np.sqrt(a)

    d = WIDTH
    return {
        "input": matrix(INPUTS, d),
        "bias": np.zeros(d),
        "qkv": matrix(d, 3 * d),
        "output": matrix(d, d),
        "up": matrix(d, 2 * d),
        "bias_up": np.zeros(2 * d),
        "down": matrix(2 * d, d),
        "weight": np.zeros(d),
        "offset": np.zeros(1),
    }


def tokens(base, reward, gram, valid):
    """One anonymous summary per real transition. The latest one is the time origin."""
    h = base.shape[-1]
    recent = np.arange(1 - h, 1, dtype=float) / 18
    square = np.diagonal(gram, axis1=-2, axis2=-1) - 1
    distance = np.maximum(0, square + square[..., -1:] - 2 * (gram[..., -1] - 1))
    fields = [
        reward,
        base,
        reward - base,
        recent,
        reward[..., -1:],
        base[..., -1:],
        np.sqrt(distance),
        square,
        gram[..., -1] - 1,
    ]
    return np.stack(np.broadcast_arrays(*fields), axis=-1) * valid[..., None]


def importance(inputs, valid, w, mode, *, xp=np):
    """Same computation for NumPy inference and differentiable training.

    All keys precede the current decision. No scores are produced for earlier
    decisions from this window, so the historical rows may attend to one another.
    """
    if mode == "age":
        return (1 + 0.999999 * xp.tanh(w["age"])) * valid
    if mode not in ("attention", "local"):
        raise ValueError("Unknown estimator")

    def norm(a):
        return a / xp.sqrt((a * a).mean(-1)[..., None] + 1e-5)

    x = xp.tanh(inputs @ w["input"] + w["bias"])
    projected = norm(x) @ w["qkv"]
    channels = WIDTH // HEADS
    heads = projected.reshape(*x.shape[:-1], 3, HEADS, channels)
    q, k, v = (heads[..., i, :, :].swapaxes(-2, -3) for i in range(3))
    if mode == "attention":
        logits = q @ k.swapaxes(-1, -2) / channels**0.5
        mask = valid[..., None, None, :]
        logits = logits - (1 - mask) * 1.0e6
        if xp is np:
            a = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            a /= a.sum(axis=-1, keepdims=True)
        else:
            a = logits.softmax(-1)
        message = a @ v
    else:
        # Keep the projections and residuals. Every row now gates only its own values.
        message = xp.tanh(q * k / channels**0.5) * v
    x = x + message.swapaxes(-2, -3).reshape(x.shape) @ w["output"]
    x = x + xp.tanh(norm(x) @ w["up"] + w["bias_up"]) @ w["down"]
    logits = norm(x) @ w["weight"] + w["offset"]
    return (1 + 0.999999 * xp.tanh(logits)) * valid


def solve(base, reward, gram, confidence, eye, *, xp=np):
    """Dual weighted ridge, weighted slope calibration and intercept.

    The Gram matrix includes the constant feature. The returned dual
    coefficients multiply *nonconstant* features. The intercept preserves the
    weighted mean of the uncalibrated local fit.
    """
    # A padded row contributes zero and has a finite derivative at zero.
    root = xp.sqrt(confidence + (confidence == 0)) * (confidence > 0)
    system = root[..., :, None] * gram * root[..., None, :] + PENALTY * eye
    rhs = root * (reward - base)
    if xp is np:
        dual = np.linalg.solve(system, rhs[..., None])[..., 0] * root
    else:
        # Positive definite by construction. Check finiteness at each epoch.
        dual = xp.linalg.solve_ex(system, rhs[..., None])[0][..., 0] * root
    total = confidence.sum(-1)
    average = confidence / (total + (total == 0))[..., None]
    centered = base - (average * base).sum(-1)[..., None]
    residual = reward - (average * reward).sum(-1)[..., None]
    slope = (confidence * centered * residual).sum(-1) / ((confidence * centered**2).sum(-1) + PENALTY)
    shrink = xp.clip(slope, 0, 1)
    shift = ((average[..., None, :] @ (gram - 1))[..., 0, :] * dual).sum(-1)
    return dual * (1 - shrink[..., None]), dual.sum(-1) + shrink * shift


def features(model, readings, gain):
    base, _, scaled, _ = model._features(readings, gain)
    flat = scaled.reshape(*base.shape, -1)
    return base, flat / np.sqrt(flat.shape[-1])


class WeightedProbe(context_learning.CalibratedProbe):
    """Choose one confidence per measured outcome, shared by every proposed action."""

    def adjust(self, memory, past=None):
        valid = memory[:, -1]
        gain, _ = self._gain(past, memory.shape[-1] - 2)
        readings = np.where(valid[:, None] > 0, memory[:, :-2], 0)
        base, x = features(self, readings, gain)
        gram = x @ x.T + 1
        reward = np.where(valid > 0, memory[:, -2], 0)
        confidence = importance(tokens(base, reward, gram, valid), valid, self.rule, self.mode_name)
        coeff, bias = solve(base, reward, gram, confidence, self.eye)
        return coeff @ x, float(bias), gain


def configure(base, case, rule=None):
    if case == "adaptive":
        return adaptive_reward.configure(base, "last16-check2")
    if case in ("fixed8", "fixed18"):
        net = selection.configure(base, "p0.001")
        net.reward_window = int(case[5:])
        return net
    expected = initialize(0, case)
    if (
        rule is None
        or rule.keys() != expected.keys()
        or any(rule[k].shape != v.shape or not np.isfinite(rule[k]).all() for k, v in expected.items())
    ):
        raise ValueError("Unexpected learned weight shapes or values")
    net = WeightedProbe(0, "full-slope", penalty=PENALTY)
    for model_w, reference in zip(net.weights, base.weights, strict=True):
        if model_w.shape != reference.shape:
            raise ValueError("Unexpected predictor shape")
        model_w[:] = reference
    net.mode_name, net.reward_window, _ = LEARNED[case]
    net.eye = np.eye(net.reward_window)
    net.rule = {key: value.copy() for key, value in rule.items()}
    net.weights.extend(net.rule.values())
    return net


def checkpoint(folder, case, seed):
    return Path(folder) / f"{case}-{seed}.npz"


def load(base_path, case, folder, seed):
    base = demo.load(base_path, centered=True)
    rule = None
    if case in LEARNED:
        with np.load(checkpoint(folder, case, seed), allow_pickle=False) as archive:
            rule = dict(archive)
    return configure(base, case, rule)
