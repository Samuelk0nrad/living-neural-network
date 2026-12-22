"""Separate order sensitivity from pairing the right set of observations to a menu."""

import numpy as np

from ..adaptation import results
from . import choices, scoring, spec

CASES = (
    "switch-value",
    "switch-nohistory",
    "sequence-value",
    "sequence-pool",
    "sequence-margin",
    "sequence-margin-pool",
    "relative-regret",
    "relative-residual",
    "switch-replan10",
)
REPEATS = 8


def temporal_shuffle(history, keys, keep_last):
    """Shuffle whole valid records within a menu, retaining all zero padding."""
    if history.shape[:2] != keys.shape or not np.all((keys >= 0) & (keys < 1)):
        raise ValueError("Need one random key per history row")
    priority = np.where(history[..., 0] == 1, keys, -1.0)
    if keep_last:
        priority[:, -1] = 2.0
    order = priority.argsort(axis=1, kind="stable")
    return np.take_along_axis(history, order[..., None], axis=1)


def compare(tapes, weights):
    blocks = {case: [] for case in CASES}
    for pos, init in enumerate(spec.FITS):
        rng = np.random.default_rng([10047, init])
        h, m, y = [tapes[k][pos] for k in ("history", "menu", "rewards")]
        gaps = np.where(m[..., 0], y, -np.inf).max(1)[:, None] - y
        rows = np.arange(len(h))
        keys = rng.random((REPEATS, *h.shape[:2]))
        trials = [h] + [temporal_shuffle(h, r, keep) for keep in (False, True) for r in keys]
        for case in CASES:
            rule = scoring.Rule(case, weights[init, case])
            choices_for_order = np.stack([rule.index(x, m) for x in trials])
            cost = gaps[rows, choices_for_order]
            actual = cost[0]
            diffs = (cost[1:] - actual).reshape(2, REPEATS, -1)
            changed = (choices_for_order[1:] != choices_for_order[0]).reshape(2, REPEATS, -1)
            column = np.stack([actual, *diffs.mean(1), *changed.mean(1)])
            blocks[case].append(column.reshape(5, *choices.SHAPE))
    out = {}
    for group, cohort in (("main", choices.MAIN), ("transfer", choices.EXTRA)):
        positions = [choices.BODIES.index(k) for k in cohort]
        out[group] = {}
        for case, values in blocks.items():
            raw = np.stack(values)[:, :, positions].mean(axis=(2, 3, 4, 5))
            actual, all_diff, older_diff, changed, changed_older = raw.T
            out[group][case] = {
                "mean": float(actual.mean()),
                "full": results.estimate(-all_diff, choices.DRAWS),
                "older": results.estimate(-older_diff, choices.DRAWS),
                "change_full": float(changed.mean()),
                "change_older": float(changed_older.mean()),
            }
    return out
