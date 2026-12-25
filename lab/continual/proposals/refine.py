"""One query of the frozen ranker guides the location of the second query."""

import numpy as np

from ..trust.relative import EPS

CASES = ("refine-elite", "refine-soft", "refine-bounded", "refine-slope")


def _moments(probes, weights):
    weights = (weights / weights.sum(axis=1, keepdims=True))[..., None]
    center = (probes * weights).sum(axis=1, keepdims=True)
    variance = (weights * (probes - center) ** 2).sum(axis=1, keepdims=True)
    return center, variance


def _slope(x, z):
    """Solve the regularized linear fit in the smaller of action and probe space."""
    weight = np.maximum(EPS, 0.1 * (x**2).sum(axis=2).mean(axis=1))[:, None, None]
    xt = x.swapaxes(1, 2)
    if x.shape[2] <= x.shape[1]:
        ridge = weight * np.eye(x.shape[2])
        g = np.linalg.solve(xt @ x + ridge, xt @ z[..., None])
    else:
        ridge = weight * np.eye(x.shape[1])
        g = xt @ np.linalg.solve(x @ xt + ridge, z[..., None])
    return np.tanh(g.swapaxes(1, 2))


def propose(case, probes, forecasts, probe_scores, noise):
    """Generate bounded commands from the nine probes without any additional model calls.

    Forecasts are already reflected in Rank scores. The four search rules
    do not need to read them a second time. Noise is supplied by the
    caller so seeded experiments can use common random numbers.
    """
    if case not in CASES:
        raise ValueError(f"Unknown refinement {case!r}")
    x, f, s, u = (np.asarray(a, dtype=np.float64) for a in (probes, forecasts, probe_scores, noise))
    if x.ndim != 3 or x.shape[1] != 9 or not x.shape[2] or f.shape != (*x.shape[:2], 4) or s.shape != x.shape[:2]:
        raise ValueError("Expected nine probes with four forecasts and one Rank score each")
    if u.ndim != 3 or u.shape[::2] != x.shape[::2] or u.shape[1] not in (10, 12):
        raise ValueError("Expected 10 or 12 noise vectors on the same motors")
    if any(not np.isfinite(a).all() for a in (x, f, s, u)) or np.any(abs(x) > 1) or np.any(abs(u) > 1):
        raise ValueError("Expected finite inputs, with commands and noise in [-1, 1]")

    if case == "refine-elite":
        # Include every tie at the cutoff to avoid privileging probe order.
        weights = s >= np.partition(s, -3, axis=1)[:, -3:-2]
        center, variance = _moments(x, weights)
    else:
        centered = s - s.mean(axis=1, keepdims=True)
        z = centered / np.maximum(EPS, np.sqrt(np.mean(centered**2, axis=1, keepdims=True)))
        if case == "refine-slope":
            center = _slope(x, z)
        else:
            center, variance = _moments(x, np.exp(z))

    if case in ("refine-elite", "refine-soft"):
        # Variance of the input uniform is 1/3 before clipping to the actuator range.
        output = center + np.sqrt(3 * variance) * u
        output[:, :1] = center
        return np.clip(output, -1, 1)

    base = u[:, : u.shape[1] // 2]
    base = base * np.max(abs(base), axis=-1, keepdims=True)
    paired = np.concatenate((base, -base), axis=1)
    # This map preserves both limits and has nonnegative derivative on the box.
    return np.clip(paired + 0.5 * center * (1 - paired**2), -1, 1)
