"""Evaluate the original two-step objective on new synthetic trajectories using frozen weights."""

import hashlib
import json
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from ...transfer.model import SCALE
from .. import selection
from ..data import SHAPES
from ..run import arguments, run
from . import motion, scale, scale_data, trust

SOURCE = trust.FOLDER / "data/unseen.json"
SEED = 732311
CHUNK = 256
METRICS = ("loss", "motion_mse", "motion_bias", "reward_mse", "gap_mse", "correct", "cost")
KEYS = tuple(product(scale.CASES, selection.INITS))


@cache
def validation():
    values = [scale_data.dataset(SEED, j, 1) for j in range(len(SHAPES))]
    h = hashlib.sha256()
    for block in values:
        for x in block:
            h.update(x)
    return values, h.hexdigest()


def statistics(loss, forecast, predicted, target):
    """The training objective compares a held command with zero on two identical copies."""
    actual = target[..., :-1].cumsum(axis=2).reshape(forecast.shape)
    residual = forecast * SCALE - actual
    labels = target[..., -1].reshape(predicted.shape)

    def advantage(scores):
        return (scores[:, :2] - scores[:, 2:]).mean(1)

    error = predicted - labels
    measured = advantage(labels)
    agreement = (1 + np.sign(advantage(predicted)) * np.sign(measured)) / 2
    return np.array(
        [
            loss,
            np.mean(residual**2),
            np.mean(residual),
            np.mean(error**2),
            np.mean(advantage(error) ** 2),
            np.mean(agreement),
            np.mean((1 - agreement) * np.abs(measured)),
        ]
    )


def measure(case, init, folder):
    import torch

    from . import accelerated as ac

    torch.set_num_threads(1)
    data, digest = validation()
    path = motion.checkpoint(folder, case, init)
    meta = json.loads(path.with_suffix(".json").read_text())
    scale.verify_row(meta, init, case, path)
    net = scale.load(path, case, "fixed8")
    outputs = []
    with torch.no_grad():
        weights = ac.parameters(net, "cpu", torch.float64)
        eye = torch.eye(8, dtype=torch.float64)
        for block in data:
            chunks = []
            for j in range(0, scale_data.PAIRS, CHUNK):
                arrays = tuple(a[j : j + CHUNK] for a in block)
                if len(arrays[0]) != CHUNK:
                    raise ValueError("Unbalanced validation batch")
                batch = ac.tensors(arrays, "cpu", torch.float64)
                loss, forecast, predicted = ac.objective(
                    weights, batch, scale.CASES[case][1], eye, penalty=0.01, details=True
                )
                chunks.append(statistics(loss.item(), forecast.numpy(), predicted.numpy(), arrays[-1]))
            outputs.append(np.mean(chunks, axis=0).tolist())
    return {"init": init, "case": case, "sha256": meta["sha256"], "data": digest, "by_layout": outputs}


def settings():
    return {
        "seed": SEED,
        "metrics": METRICS,
        "layouts": SHAPES,
        "penalty": 0.01,
        "strength": 60,
        "pairs_per_layout": scale_data.PAIRS,
        "chunk": CHUNK,
        "precision": "float64",
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--folder", type=Path, default=scale.OUTPUT)
    args = parser.parse_args()
    run(args, [(k, i, args.folder) for k, i in KEYS], measure, **settings())
