"""Public four-device flight summaries and matched training-fit comparisons."""

import json
from numbers import Real

import numpy as np

from . import cold_scan


def flight_rows(data):
    """Return original scores followed by nonempty 0 ms and 40 ms views.

    The lag flag is the second wiring column. All widths, modes and models
    share the same launch mask. These views describe the same training fits.
    """
    data = dict(data)  # Materialize an NPZ once, before repeated reads.
    meta = cold_scan.validate(data)
    delayed = data["wiring"][:, 1]
    rows = []

    def append(panel, lag_ms):
        for row in cold_scan.summary(panel):
            scores = {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}
            rows.append({**scores, "lag_ms": lag_ms})

    append(data, None)
    for lag_ms, mask in ((0, ~delayed), (40, delayed)):
        if mask.any():
            subset = {
                "panel": np.array(json.dumps({**meta, "batch": int(mask.sum())})),
                "values": data["values"][..., mask, :],
                "wiring": data["wiring"][mask],
            }
            append(subset, lag_ms)
    return rows


def paired(fits):
    """Summarize one finite, already paired difference per parent training fit.

    Sort by numeric fit ID, then sample n complete pairs with replacement
    100,000 times using NumPy default_rng(5818000). The 2.5th and 97.5th
    percentiles of the means describe variation conditional on these worlds.
    A single fit provides no estimate of between-fit uncertainty.
    """
    if (
        not isinstance(fits, dict)
        or not fits
        or any(type(k) is not int or k < 0 or isinstance(v, bool) or not isinstance(v, Real) for k, v in fits.items())
    ):
        raise ValueError("Expected one numeric difference per integer parent fit")
    by_fit = {str(k): float(fits[k]) for k in sorted(fits)}
    x = np.array(list(by_fit.values()))
    if not np.isfinite(x).all():
        raise ValueError("Expected finite paired differences")
    n = len(x)
    interval = None
    if n > 1:
        draws = np.random.default_rng(5_818_000).integers(n, size=(100_000, n))
        interval = np.quantile(x[draws].mean(1), (0.025, 0.975)).tolist()
    return {
        "n": n,
        "by_fit": by_fit,
        "positive": int((x > 0).sum()),
        "mean": float(x.mean()),
        "interval": interval,
    }
