"""Keep the existing per-sensor features, with optional learned modulation across anonymous wires."""

from typing import NamedTuple

import numpy as np

from ..attention import motion, scale

BASE = "small-attention"
FEATURES = 24


class Recipe(NamedTuple):
    ridge: float = 0.01
    window: bool = False
    slope: bool = False
    features: str = "plain"
    gradient: str = "full"

    def settings(self):
        value = self._asdict()
        if self.gradient == "full":
            value.pop("gradient")
        return value

    @property
    def architecture(self):
        return BASE if self.features == "plain" else f"{BASE}-{self.features}"

    @property
    def parameters(self):
        return scale.dimensions(BASE)[-1] + (0 if self.features == "plain" else FEATURES**2)


CASES = {
    "original": Recipe(),
    "ridge": Recipe(0.001),
    "window": Recipe(window=True),
    "ridge-window": Recipe(0.001, True),
    "slope": Recipe(slope=True),
    "ridge-slope": Recipe(0.001, slope=True),
    "window-slope": Recipe(window=True, slope=True),
    "matched": Recipe(0.001, True, True),
    "local": Recipe(features="local"),
    "cross": Recipe(features="cross"),
    "matched-local": Recipe(0.001, True, True, "local"),
    "matched-cross": Recipe(0.001, True, True, "cross"),
}
CALIBRATION = {
    "original": CASES["original"],
    "slope": CASES["slope"],
    "stop-slope": CASES["slope"]._replace(gradient="stop-slope"),
    "matched": CASES["matched"],
    "stop-matched": CASES["matched"]._replace(gradient="stop-slope"),
    "stop-both": CASES["matched"]._replace(gradient="stop-both"),
    "anchored": CASES["matched"]._replace(gradient="anchored"),
}
INTERACTIONS = {
    **{k: CASES[k] for k in ("original", "local", "cross")},
    **{k: Recipe(features=k) for k in ("prior-local", "prior-cross", "fit-local", "fit-cross", "prior-pool")},
}
WEIGHTING = ("self", "uniform", "select")
POSITIONS = ("", "prior-", "fit-")
SELECTION = {
    "original": CASES["original"],
    **{prefix + key: Recipe(features=prefix + key) for prefix in POSITIONS for key in WEIGHTING},
}
RECIPES = {**CASES, **CALIBRATION, **INTERACTIONS, **SELECTION}
ADAPTATION = tuple(k for k, r in CASES.items() if r.features == "plain")
SENSORS = tuple(k for k, r in CASES.items() if r.features != "plain")


def selection_matrix(init):
    """Store A and B transposed next to one another in the same 24 by 24 weight slot."""
    width = FEATURES // 2
    matrix = np.zeros((FEATURES, FEATURES))
    scale = np.sqrt(6 / (FEATURES + width))
    matrix[:, :width] = np.random.default_rng([init, 9619]).uniform(-scale, scale, size=(FEATURES, width))
    return matrix


def select(h, matrix, kind):
    """Mix the unordered sensors within each reading. Even the fixed controls learn the values."""
    n = h.shape[-2]
    if n == 1 and kind != "self":
        return h
    a, b = np.split(matrix, 2, axis=-1)
    z = h @ a
    values = np.tanh(z)
    if kind == "self":
        context = values
    elif kind == "uniform":
        context = (values.sum(axis=-2, keepdims=True) - values) / (n - 1)
    elif kind == "select":
        q, k = np.split(z, 2, axis=-1)
        logits = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
        logits[..., np.eye(n, dtype=bool)] = -np.inf
        weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
        weights /= weights.sum(axis=-1, keepdims=True)
        context = weights @ values
    else:
        raise ValueError("Unknown sensor weighting")
    return h * (1 + np.tanh(context @ b.T))


def modulate(h, matrix, kind):
    """The sensor axis is second to last. No reduction over examples, times or actions."""
    if kind in WEIGHTING:
        return select(h, matrix, kind)
    if kind == "local":
        context = h
    elif kind == "cross":
        if h.shape[-2] == 1:
            return h
        context = (h.sum(axis=-2, keepdims=True) - h) / (h.shape[-2] - 1)
    else:
        raise ValueError("Unknown feature context")
    return h * (1 + np.tanh(context @ matrix))


class Interaction(scale.Predictor):
    """Preserve calibration, the ridge fit and the motion model. Change their shared input features."""

    def __init__(self, init, architecture):
        kind = architecture.removeprefix(BASE + "-")
        if (
            (kind not in INTERACTIONS and kind not in SELECTION)
            or kind == "original"
            or architecture != BASE + "-" + kind
        ):
            raise ValueError("Invalid interaction checkpoint")
        width, projection, _ = scale.dimensions(BASE)
        super().__init__(init, width, 8, projection, scale.CASES[BASE][1])
        self.kind = kind
        self.matrix = selection_matrix(init) if kind in SELECTION else np.zeros((FEATURES, FEATURES))
        self.weights.insert(-7, self.matrix)

    def _features(self, x, gain):
        slope, bias, out, intercept = self.readout
        hidden = np.tanh(x[..., None] * slope + bias)
        h = hidden * gain
        branch, _, gate = self.kind.rpartition("-")
        if gate == "pool":
            pooled = h.sum(axis=-2) / np.sqrt(x.shape[-1])
            pooled *= 1 + np.tanh(h.mean(axis=-2) @ self.matrix)
            design = h
        else:
            changed = modulate(h, self.matrix, gate)
            design = h if branch == "prior" else changed
            pooled = (h if branch == "fit" else changed).sum(axis=-2) / np.sqrt(x.shape[-1])
        return np.tanh(pooled @ out + intercept), hidden, design, pooled


def factory(seed, architecture):
    return scale.model(seed, BASE) if architecture == BASE else Interaction(seed, architecture)


def path(folder, case, init):
    return motion.checkpoint(folder / case, RECIPES[case].architecture, init)


def load(file, case):
    """All treatment arms use the unmodified live adaptation, regardless of training settings."""
    recipe = RECIPES[case]
    net = scale.load(file, recipe.architecture, "adaptive", factory=factory)
    if (net.history, net.reward_window, net.window, net.held, net.variant, net.penalty) != (
        8,
        18,
        16,
        2,
        "full-slope",
        0.001,
    ) or sum(w.size for w in net.weights) != recipe.parameters:
        raise ValueError("Unexpected deployment configuration")
    return net
