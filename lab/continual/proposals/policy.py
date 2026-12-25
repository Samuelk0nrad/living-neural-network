"""Shared interface for proposing commands. No simulator inputs are supplied here."""

from importlib import import_module

import numpy as np


def probe_indices(k):
    if k not in (19, 21):
        raise ValueError("Expected 19 or 21 commands")
    n = k // 2
    return [0, 1, 2, 3, 4, n + 1, n + 2, n + 3, n + 4]


def extra(case, weights, history, commands, probes, forecasts, probe_scores, noise):
    family = case.partition("-")[0]
    if family not in ("direct", "refine", "hybrid"):
        raise ValueError("Unknown proposal family")
    method = import_module("." + family, package=__package__)
    if case not in method.CASES:
        raise ValueError("Unknown proposal method")
    if family == "direct":
        result = method.propose(case, weights, history, commands, noise)
    elif family == "refine":
        result = method.propose(case, probes, forecasts, probe_scores, noise)
    else:
        result = method.propose(case, weights, history, commands, probes, forecasts, probe_scores, noise)
    result = np.asarray(result, dtype=float)
    if result.shape != noise.shape or not np.isfinite(result).all() or np.any(abs(result) > 1):
        raise ValueError(f"{case} must return finite bounded motor commands at the requested budget")
    return result


def ranked(rule, history, forecasts):
    n, k, _ = forecasts.shape
    menu = np.zeros((n, max(21, k), 5))
    menu[:, :k, 0] = 1
    menu[:, :k, 1:] = forecasts
    return rule.scores(history, menu)[:, :k]
