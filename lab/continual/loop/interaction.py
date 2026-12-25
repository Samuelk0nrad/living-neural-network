"""Evaluation only. Can a forecast express a change of motor preference across a second motor?"""

import numpy as np

from .. import motion_check
from . import archive, direction, streaming

STARTS = tuple(range(330000, 330016))
BODIES = tuple(b for b in streaming.MAIN if motion_check.body(b, 0).motors >= 2)
TAPE = 120467
WIDE = 0.7
MIN_GAP = 1e-5
RANGES = ("wide", "local")
CORNERS = ("++", "+-", "-+", "--")
SIGNS = np.array(((1, 1), (1, -1), (-1, 1), (-1, -1)), dtype=np.float32)


def commands(first, starts, cycle):
    """Keep all unselected ports fixed. Both ranges use the same pair on the same history."""
    if first.ndim != 2 or len(starts) != len(first) or first.shape[1] < 2:
        raise ValueError("Provide at least two motors per life")
    pair = np.stack([np.random.default_rng([s, cycle, TAPE]).choice(first.shape[1], 2, replace=False) for s in starts])[
        :, None, :
    ]
    life = np.arange(len(first))[:, None, None]
    corner = np.arange(4)[None, :, None]
    choices = np.repeat(first[:, None], 9, axis=1)
    choices[life, corner + 1, pair] = WIDE * SIGNS
    choices[life, corner + 5, pair] = np.clip(first[life, pair] + direction.STEP * SIGNS, -1, 1)
    return choices


def _metadata(keys, actor, *, bodies=BODIES, starts=STARTS, **study):
    meta = direction._metadata(keys, actor, bodies=bodies, starts=starts, **study)
    if min(meta["motors"]) < 2:
        raise ValueError("A motor interaction requires two distinct ports")
    meta.update(tape=TAPE, wide=WIDE, min_gap=MIN_GAP, choices=("original", *(r + c for r in RANGES for c in CORNERS)))
    return meta


def collect(readers, jobs, *, actor="w3072", **study):
    return direction._collect(readers, jobs, _metadata(readers, actor, **study), commands)


def validate(data, reader_keys, *, actor="w3072", **study):
    direction._validate(data, _metadata(reader_keys, actor, **study), commands)


def _edges(values):
    """Motor A at B high and low, followed by motor B at A high and low."""
    gap = values[..., [0, 1, 0, 2]] - values[..., [2, 3, 1, 3]]
    return gap.reshape(*values.shape[:-1], 2, 2)


def _flips(edges):
    return (abs(edges) > MIN_GAP).all(-1) & (np.sign(edges[..., 0]) != np.sign(edges[..., 1]))


def metrics(forecast, score):
    """Compare four ordered corners at a common horizon. Rounding can break exact additivity."""
    forecast, score = np.asarray(forecast, float), np.asarray(score, float)
    if forecast.shape != score.shape or not score.size or score.shape[-1] != 4:
        raise ValueError("Align all four corners per check")
    predicted, actual = _edges(forecast), _edges(score)
    mixed = actual[..., 0, 0] - actual[..., 0, 1]
    estimate = predicted[..., 0, 0] - predicted[..., 0, 1]
    active = abs(mixed) > MIN_GAP
    flips = _flips(actual)
    cases = flips.any(-1)
    # On a true flip both edges have material reward gaps. A prediction tie splits each edge.
    credit = 0.5 + 0.5 * np.sign(predicted[flips]) * np.sign(actual[flips])
    robust = ((credit == 1) & (abs(predicted[flips]) > MIN_GAP)).all(-1)
    return {
        "cases": int(mixed.size),
        "mae": float(abs(estimate - mixed).mean()),
        "zero_mae": float(abs(mixed).mean()),
        "max_abs_prediction": float(abs(estimate).max()),
        "mean_abs_prediction": float(abs(estimate).mean()),
        "active_count": int(active.sum()),
        "active_fraction": float(active.mean()),
        "flip_count": int(flips.sum()),
        "flip_fraction": float(flips.mean()),
        "case_flip_count": int(cases.sum()),
        "case_flip_fraction": float(cases.mean()),
        "predicted_flips": int(_flips(predicted).sum()),
        "flip_edge": float(credit.mean()) if credit.size else None,
        "flip_both": float(credit.prod(-1).mean()) if credit.size else None,
        "robust_both": float(robust.mean()) if credit.size else None,
        "order": direction._order(predicted, actual),
    }


def summary(data, **study):
    keys = data["readers"].tolist()
    validate(data, keys, actor=str(data["actor"]), **study)
    trace, forecast = data["trace"], data["forecast"]
    result = {k: {} for k in keys}
    for d, delay in enumerate(archive.DELAYS):
        for i, name in enumerate(keys):
            entry = result[name][str(delay)] = {}
            for j, kind in enumerate(RANGES):
                choices = slice(1 + 4 * j, 5 + 4 * j)
                entry[kind] = {
                    str(ms): metrics(forecast[i, :, d, ..., choices], trace[:, d, ..., choices, : ms // 40].mean(-1))
                    for ms in (40, 160)
                }
    return result
