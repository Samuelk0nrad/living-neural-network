"""Reweight simulator visits by the cost of choosing the wrong forecast, before fitting."""

import numpy as np

from . import relative, sequence, spec, switch

BASES = {
    "switch": (switch, "switch-value"),
    "sequence": (sequence, "sequence-margin"),
    "relative": (relative, "relative-regret"),
}
EPOCHS, BATCH = switch.EPOCHS, switch.BATCH
MODES = ("uniform", "root", "equal", "random", "keep", "replay")
_METHODS = {
    f"balance-{mode}-{kind}": (mode, module, case) for mode in MODES[1:] for kind, (module, case) in BASES.items()
}
CASES = tuple(_METHODS)


def differences(menu, rewards):
    """Signed benefit of switching commands. Consult the two simulated rewards during training only."""
    m = np.asarray(menu, dtype=np.float64)
    y = np.asarray(rewards, dtype=np.float64)
    if m.ndim != 3 or not len(m) or m.shape[1:] != (spec.WIDTH, len(spec.COLUMNS)) or y.shape != m.shape[:2]:
        raise ValueError("Expected complete training menus with one measured reward per command")
    valid = m[..., 0] > 0
    if not valid.any(1).all() or not np.isfinite(m[valid]).all() or not np.isfinite(y[valid]).all():
        raise ValueError("Each menu needs at least one valid command and finite training values")
    values = np.where(valid[..., None], m[..., 1:], 0.0)
    means = (values[..., ::2] + values[..., 1::2]) * 0.5
    prior, live = np.where(valid[..., None], means, -np.inf).argmax(1).T
    rows = np.arange(len(y))
    return y[rows, live] - y[rows, prior]


def indices(mode, menu, rewards, *, seed):
    """Select the original number of rows. Keep and Replay replace only ties.

    In Equal and Root, counts within a sign are proportional to original
    counts divided by total absolute impact for that sign or its square
    root. Keep reaches for the same balance as Equal without discarding
    any signed evidence. Random and Replay remove the sign preference
    while keeping the duplication counts of Equal and Keep respectively.
    """
    if mode not in MODES:
        raise ValueError("Unknown resampling mode")
    delta = differences(menu, rewards)
    rows = np.arange(len(delta))
    positive = np.flatnonzero(delta > 0)
    negative = np.flatnonzero(delta < 0)
    if mode == "uniform" or not len(positive) or not len(negative):
        return rows
    n = len(positive) + len(negative)
    benefit, harm = delta[positive].sum(), -delta[negative].sum()
    if mode in ("keep", "replay"):
        donor = np.flatnonzero(delta == 0)
        receiver = negative if benefit > harm else positive
        # Replay enough examples from the smaller side to close the gap
        # at its current mean effect. Never exceed the number of ties.
        short = min(benefit, harm)
        extra = abs(benefit - harm) * len(receiver)
        count = len(donor) if extra >= len(donor) * short else round(extra / short)
    else:
        # Opposite masses are proportional to reciprocal own masses.
        weights = np.array([harm, benefit])
        if mode == "root":
            weights = np.sqrt(weights)
        weights *= [len(positive), len(negative)]
        target = min(n - 1, max(1, round(n * weights[0] / weights.sum())))
        count = abs(len(positive) - target)
        donor, receiver = (positive, negative) if len(positive) > target else (negative, positive)
    rng = np.random.default_rng([seed, 11011])
    drop = rng.permutation(donor)[:count]
    repeat = np.resize(rng.permutation(receiver), count)
    if mode in ("random", "replay"):
        # Relabel affected nonzero indices uniformly. Tie positions stay
        # fixed, so Keep and Replay exclude exactly the same tied rows.
        eligible = np.flatnonzero(delta != 0)
        permute = rows.copy()
        permute[eligible] = rng.permutation(eligible)
        drop, repeat = permute[drop], permute[repeat]
    rows[drop] = repeat
    return rows


def _method(case):
    if case not in _METHODS:
        raise ValueError("Unknown balanced training method")
    return _METHODS[case]


def fit(case, history, menu, rewards, *, seed, device="cpu"):
    """Use the unmodified optimizer, schedule, labels and model for this selection of examples."""
    mode, module, base = _method(case)
    if len(history) != len(menu):
        raise ValueError("Expected one history per menu")
    rows = indices(mode, menu, rewards, seed=seed)
    return module.fit(base, history[rows], menu[rows], rewards[rows], seed=seed, device=device)


def scores(case, weights, history, menu):
    """At deployment the original scorer has no access to the resampling decision."""
    _, module, base = _method(case)
    return module.scores(base, weights, history, menu)
