"""Layer-wise Adam rate multipliers for the shared motion predictor."""

import numpy as np

from ..ports import PortPredictor
from . import retrieval, scale


def multipliers(model, exponent):
    """Return one factor per parameter tensor, to be applied *after* Adam normalization."""
    if (
        isinstance(exponent, bool)
        or not isinstance(exponent, (int, float, np.integer, np.floating))
        or exponent not in (0, 0.5, 1)
    ):
        raise ValueError("Choose a width exponent of 0, 0.5 or 1")
    if not isinstance(model, retrieval.Predictor) or model.history != retrieval.LOCAL:
        raise ValueError("Expected the shared eight-step predictor")
    dynamics = model.dynamics
    reads = isinstance(dynamics, retrieval.ReadHistory)
    local = dynamics.local if reads else dynamics
    mode = getattr(dynamics, "mode", "original")
    w, h = model.width, model.history
    if (
        not isinstance(local, PortPredictor)
        or local.history != h
        or local.width != w
        or w <= 0
        or dynamics.history != h
        or dynamics.width != w
        or mode not in scale.MODES
        or reads != (mode != "original")
    ):
        raise ValueError("Unrecognized motion predictor")

    # Check order as well as shapes. The command weights, several biases
    # and the movement output all have shape (w,) but different roles.
    shapes = [(h, 2 * w), (2 * w,), (w, w), (h, w), (w,), (w,), (w,), (w,), (1,)]
    expected = list(local.weights)
    base, projection, _ = scale.dimensions("small-" + mode)
    ratios = {2: base / w, 7: base / w}
    if reads:
        heads, lags, size = retrieval.HEADS, retrieval.LAGS, dynamics.head_size
        if size <= 0:
            raise ValueError("Expected nonempty retrieval heads")
        dim = heads * size
        shapes += [(lags, dim), (heads, lags, size), (heads, lags, size), (dim, w)]
        expected.extend(dynamics.projections)
        ratios[12] = projection / dim
    if len(expected) != len(dynamics.weights) or any(
        a is not b for a, b in zip(expected, dynamics.weights, strict=True)
    ):
        raise ValueError("Motion parameters do not follow the expected order")
    shapes += [(24,), (24,), (24,), (1,), (h, 24), (24,), (24,)]
    expected.extend(model.readout)
    expected.extend(model.importance)
    if len(model.weights) != len(shapes) or len({id(x) for x in expected}) != len(shapes):
        raise ValueError("Unexpected parameter count or shared storage")
    for array, target, shape in zip(model.weights, expected, shapes, strict=True):
        if (
            array is not target
            or not isinstance(array, np.ndarray)
            or array.shape != shape
            or array.dtype.kind != "f"
            or not np.isfinite(array).all()
        ):
            raise ValueError("Unexpected parameter order, shape or values")
    return tuple(float(ratios.get(i, 1.0) ** float(exponent)) for i in range(len(shapes)))
