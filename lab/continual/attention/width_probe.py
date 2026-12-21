"""Reproduce the first-batch width diagnostic on CPU without updating any parameters."""

import json

import numpy as np

from .. import selection
from . import retrieval, scale, scale_data, width

# Adam in accelerated.Trainer divides by sqrt(v) + epsilon before bias correction.
EPSILON = 1e-8 / np.sqrt(0.001)
RATIOS = ("initial", "readout", "context", "command_difference")


def first_batch(init):
    """Fetch only the layout selected by the original eight-pass schedule."""
    blocks, passes, batch, _ = scale.REGIMES["small"]
    layout, ids = next(scale_data.schedule(init, blocks, passes, batch))
    return tuple(a[ids] for a in scale_data.dataset(init, layout, blocks))


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def measure(net, batch, exponent=0):
    """Isolate proposed changes of two linear maps at their initial inputs."""
    packed, actions, target = batch
    factors = width.multipliers(net, exponent)
    _, gradients = retrieval.Objective(net, 60).loss_and_gradients(*batch)

    def step(k):
        g = gradients[k]
        return -scale.RATE * factors[k] * g / (np.abs(g) + EPSILON)

    split = actions.shape[-1] + target.shape[-1] - 1
    past = packed[:, :-1, :split].repeat(2, axis=0)
    valid = packed[:, :-1, -1].repeat(2, axis=0)
    commands = actions.reshape(-1, actions.shape[-1])
    y, saved = net.dynamics._forward(past, commands, valid=valid)
    local = saved[0] if isinstance(net.dynamics, retrieval.ReadHistory) else saved
    readout = step(7)
    dy = local[-1] @ readout
    dc = local[2].mean(1) @ step(2)
    return {
        "initial": rms(y),
        "readout": rms(dy),
        "context": rms(dc),
        "command_difference": rms(dy[::2] - dy[1::2]),
        "relative_readout": rms(readout) / rms(net.weights[7]),
        "context_below_epsilon": float(np.mean(np.abs(gradients[2]) < EPSILON)),
    }


def probe():
    rows = {mode: {"small": [], "largest": []} for mode in scale.MODES}
    for init in selection.INITS:
        batch = first_batch(init)
        for mode, sizes in rows.items():
            for size, records in sizes.items():
                net = scale.model(init, f"{size}-{mode}")
                for w in net.weights:
                    w.flags.writeable = False
                records.append(measure(net, batch))
    result = {}
    for mode, sizes in rows.items():
        pairs = list(zip(sizes["small"], sizes["largest"], strict=True))
        result[mode] = {
            "median_largest_over_small": {k: float(np.median([b[k] / a[k] for a, b in pairs])) for k in RATIOS},
            **{
                size: {k: float(np.median([r[k] for r in records])) for k in records[0]}
                for size, records in sizes.items()
            },
        }
    return result


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2, allow_nan=False))
