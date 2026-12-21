"""Test motor diversity and learning relative displacement in the current two-step model."""

from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from ..transfer.model import SCALE
from . import (
    control_selection,
    demo,
    latency_selection,
    latency_training,
    rank_training,
    ring,
    screen,
    selection,
)
from .run import arguments, run
from .worlds import Batch

# Never change a validation body. Apply randomizations only while generating
# trajectories, before the baseline and alternative futures split.
GEOMETRY = ("base", "independent", "compressed", "turning", "drag", "weak", "mixed")


def rotate(axes, angles):
    """Rotate a vector or an entire fan for each world, preserving each magnitude."""
    x, y = axes[:, 0], axes[:, 1]
    c, s = np.cos(angles), np.sin(angles)
    return np.stack((c * x - s * y, s * x + c * y), axis=1)


class VariedBatch(Batch):
    """A fixed random field of actuator directions sampled at command boundaries."""

    def __init__(self, rng, count, *, variation, **kwargs):
        if variation not in GEOMETRY:
            raise ValueError("Unknown training variation")
        super().__init__(rng, count, **kwargs)
        # Spawning leaves the generator's next requested commands unchanged.
        draws = rng.spawn(1)[0]
        if variation == "mixed":
            # Give equal probability to each individual change and unchanged physics.
            kinds = draws.choice(GEOMETRY[:-1], count)
        else:
            kinds = np.full(count, variation)
        angle = draws.uniform(-np.pi, np.pi, (count, self.motors))
        independent = kinds == "independent"
        self._axes[independent] = rotate(self._axes[independent], angle[independent])

        # Project onto a random direction, then attenuate just that component.
        # Motor directions can be nearly parallel even if both motors work.
        direction = draws.uniform(-np.pi, np.pi, count)
        unit = np.column_stack((np.cos(direction), np.sin(direction)))
        loss = draws.uniform(0.7, 1, (count, 1, 1))
        projection = (unit[:, :, None] * self._axes).sum(axis=1, keepdims=True)
        compressed = kinds == "compressed"
        self._axes[compressed] -= (loss * projection * unit[:, :, None])[compressed]

        self._field = unit * draws.uniform(0, 5, (count, 1)) * (kinds == "turning")[:, None]
        self._origin = self._x[0].copy()
        self._initial_axes = self._axes.copy()
        self._drag = np.where((kinds == "drag")[:, None], draws.uniform(5, 25, (count, 1)), self._drag)
        self._gain *= np.where((kinds == "weak")[:, None], draws.uniform(0.15, 0.65, (count, 1)), 1.0)

    def step(self, commands):
        if np.any(self._field):
            angle = (self._field * (self._x[0] - self._origin)).sum(axis=1, keepdims=True)
            self._axes = rotate(self._initial_axes, angle)
        return super().step(commands)


RELATIVE = {
    "base": (0.0, "fixed"),
    "fixed1": (1.0, "fixed"),
    "fixed4": (4.0, "fixed"),
    "fixed16": (16.0, "fixed"),
    "fixed64": (64.0, "fixed"),
    "fixed256": (256.0, "fixed"),
    "quiet1": (1.0, "quiet"),
    "quiet4": (4.0, "quiet"),
    "quiet16": (16.0, "quiet"),
    "small1": (1.0, "small"),
    "small4": (4.0, "small"),
    "small16": (16.0, "small"),
}


def half_gap(values):
    """One difference per sensor at each of the two common endpoints."""
    groups = values.reshape(-1, 2, 2, values.shape[-1])
    return (groups[:, 0] - groups[:, 1]) / 2


class RelativeMotion(rank_training.RankLoss):
    """The same reward and motion losses, with extra supervision on action effects."""

    def __init__(self, model, strength, *, coefficient, mode):
        super().__init__(model, strength)
        if coefficient < 0 or not np.isfinite(coefficient) or mode not in ("fixed", "quiet", "small"):
            raise ValueError("Invalid motion difference objective")
        self.coefficient, self.mode = coefficient, mode

    def _endpoint_loss(self, past, now, memory, prediction, delta, reward):
        loss, grad, readout = super()._endpoint_loss(past, now, memory, prediction, delta, reward)
        expected = half_gap(delta) / SCALE
        error = half_gap(prediction) - expected
        # The weights depend only on recorded prefixes or on training labels.
        weight = self.coefficient
        if self.mode == "quiet":
            latest = past[::4, -2:, -delta.shape[1] :]
            weight = weight / (0.1 + np.mean(latest**2, axis=(1, 2), keepdims=True))
        elif self.mode == "small":
            weight = weight / (0.1 + np.mean(expected**2, axis=-1, keepdims=True))
        norm = np.hypot(1, error)
        extra = np.mean(weight * (norm - 1))
        # Two predictions per difference cancel the 1/2 in the half-gap.
        g = weight * error / (norm * prediction.size)
        return float(loss + extra), grad + np.stack((g, -g), axis=1).reshape(grad.shape), readout


def fit(init, variant, **kwargs):
    if variant != "base" and variant in RELATIVE:
        coefficient, mode = RELATIVE[variant]
        objective = partial(RelativeMotion, coefficient=coefficient, mode=mode)
        return latency_training.fit(init, "ends", ticks=4, objective=objective, **kwargs)
    factory = Batch if variant == "base" else partial(VariedBatch, variation=variant)
    return latency_training.fit(init, "ends", ticks=4, batch_factory=factory, **kwargs)


def measure(init, variant, archives):
    seeds = screen.seeds(init) if init in screen.INITS else latency_selection.seeds(init)
    base, updates = fit(init, variant)
    if archives:
        demo.save(base, archives / f"geometry-{variant}-{init}.npz")
    net = selection.configure(base, "p0.001")
    row = control_selection.assess(net, 4, "radius-square", seeds)
    means = [np.mean([t["mean"] for t in row[k]]) for k in ("trials", "delayed")]
    print(f"{init} {variant} {means[0]:+.5f} {means[1]:+.5f}", flush=True)
    return {"init": init, "case": variant, "updates": updates, **row}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--geometry", action="store_true", help="Vary generated motor geometry on development seeds")
    study.add_argument("--select", action="store_true", help="Repeat the complete loss grid on selection seeds")
    args = parser.parse_args()
    cases = GEOMETRY if args.geometry else tuple(RELATIVE)
    inits = selection.INITS if args.select else screen.INITS
    run(
        args,
        [(i, k, args.archives) for k, i in product(cases, inits)],
        measure,
        cases=cases,
        inits=inits,
        bodies=screen.BODIES,
        families=ring.FAMILIES,
        lives=selection.LIVES if args.select else screen.LIVES,
        calibration="p0.001",
        proposals="radius-square",
        ticks=4,
    )
