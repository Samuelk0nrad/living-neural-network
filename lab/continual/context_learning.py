"""Use the last observed rewards to calibrate the shared model's local correction."""

from itertools import product

import numpy as np

from . import balanced, ring, screen, units
from .run import arguments, run

VARIANTS = ("slope", "full-slope", "correlation", "ridge", "tenth", "prior")
SOURCES = ("centered", "teacher", "path")
FIXED = {"prior": 0.0, "tenth": 0.1}


def fraction(base, rewards, variant):
    """Fraction of the feature-dependent correction retained after calibration."""
    if variant not in ("slope", "full-slope", "correlation"):
        raise ValueError(f"Unknown calibration {variant!r}")
    if len(base) < 2:
        return 1.0
    a = base - base.mean()
    b = rewards - rewards.mean()
    if variant == "correlation":
        agreement = (a @ b) / (np.sqrt(a @ a * (b @ b)) + 1e-10)
    else:
        # A regularized least-squares slope with a free intercept. Never divide
        # by zero when a wire or the prior is constant during the whole window.
        scale = 0.5 if variant == "slope" else 1.0
        agreement = scale * (a @ b) / (a @ a + 0.001)
    return float(np.clip(1 - agreement, 0, 1))


class CalibratedProbe(balanced.BalancedProbe):
    """Keep the original training objective and calibrate at decision time only."""

    def __init__(self, seed, variant, **kwargs):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown calibration {variant!r}")
        if variant == "ridge":
            kwargs["penalty"] = 1.0
        super().__init__(seed, "motion", True, **kwargs)
        self.variant = variant

    def adjust(self, memory, past=None):
        weights, bias, gain = super().adjust(memory, past)
        if self.variant == "ridge":
            return weights, bias, gain
        if self.variant in FIXED:
            factor = FIXED[self.variant]
            return factor * weights, factor * bias, gain
        valid = memory[:, -1].astype(bool)
        if valid.sum() < 2:
            return weights, bias, gain
        x = memory[valid, :-2]
        base, _, scaled, _ = self._features(x, gain)
        factor = fraction(base, memory[valid, -2], self.variant)
        features = scaled.reshape(len(x), -1)
        features /= np.sqrt(features.shape[1])
        # Preserve the average reward forecast on the real history. This shift
        # is common to all candidates and cannot change their ranking by itself.
        offset = (1 - factor) * np.mean(features @ weights)
        return factor * weights, float(bias + offset), gain


def calibrate(model, variant="slope"):
    """Return an independent copy. Reapply the recipe after loading numeric weights."""
    if type(model) is not balanced.BalancedProbe or model.mode != "motion" or not model.centered:
        raise ValueError("Expected the original centered motion model")
    result = CalibratedProbe(
        0,
        variant,
        history=model.history,
        width=model.width,
        features=len(model.readout[0]),
        penalty=model.penalty,
    )
    for source, destination in zip(model.weights, result.weights, strict=True):
        destination[:] = source
    return result


def fit(init, variant="slope", *, source="path"):
    """Train the original network and keep calibration separate from its weights."""
    model, steps = screen.fit(init, source)
    return calibrate(model, variant), steps


def goals(model, family, seed):
    """Keep feedback-specific behavior separate from scores on the native bodies."""
    pair = ring.pair(model, "frozen", family, seed)
    reversals = {
        test: units.visit(model, units.UnitBody(family, seed, test), seed)["late"] for test in ("original", "random")
    }
    return {
        "family": family,
        "seed": seed,
        "center": pair["center"]["center"]["late"],
        "ring": pair["ring"]["ring"]["late"],
        "cross": pair["center"]["ring"]["late"],
        "reversal": reversals["original"],
        "rescaled": reversals["random"],
    }


def measure(init, source):
    """Refit once, then evaluate the same policy with different reward estimates."""
    seeds = screen.seeds(init)
    base, steps = screen.fit(init, source)
    cases = {"centered": ("ridge", "slope"), "teacher": ("slope",), "path": VARIANTS}
    rows = []
    for variant in ("original", *cases[source]):
        model = base if variant == "original" else calibrate(base, variant)
        rows.append(
            {
                "init": init,
                "source": source,
                "variant": variant,
                "parameters": sum(w.size for w in model.weights),
                "updates": steps,
                "trials": screen.evaluate(model, init),
                "goals": [goals(model, family, seed) for family, seed in product(ring.FAMILIES, seeds)],
            }
        )
    return rows


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, list(product(screen.INITS, SOURCES)), measure, flatten=True, bodies=screen.BODIES, families=ring.FAMILIES)
