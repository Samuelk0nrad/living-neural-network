"""Train and deploy the shared dynamics model in units inferred from the last eight changes."""

import csv
import hashlib
import io
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np

from ..transfer.model import SCALE
from . import drives
from .core import advance, train
from .data import SHAPES, datasets
from .plasticity import Plasticity
from .ports import PortPredictor
from .run import arguments, run

INITS = range(290, 296)
TANKS = drives.ARCHIVE.with_name("cascaded-tanks.zip")
DIGEST = "eb0fa05851e8a7136846c2e3b61fbef87def78d0852c86ab91b02ac5db541b51"
METHODS = ("original", "deployment", "local", "scratch", "frozen", "persistence", "linear")
HORIZONS = np.array([1, 2, 4])


def read_tanks(path):
    if not path.is_file():
        raise FileNotFoundError(f"Original measurements missing at {path}. See research/round-5/signal-scale.md")
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError(f"Expected the original cascaded tanks archive at {path}")
    with zipfile.ZipFile(path) as archive, archive.open("CascadedTanksFiles/dataBenchmark.csv") as f:
        rows = csv.DictReader(io.TextIOWrapper(f, encoding="ascii"))
        # Only the estimation record is used. Do not retain validation columns.
        pair = np.array([(float(r["uEst"]) / 10, float(r["yEst"])) for r in rows])
    if pair.shape != (1024, 2) or not np.isfinite(pair).all():
        raise ValueError("Invalid tank measurements")
    return pair[:-1, :1], pair[:, 1]


def encode(past, motors):
    """One unit per reading and forecast start, independent of the current target."""
    delta = past[..., motors:]
    rms = np.sqrt((delta**2).mean(axis=-2))
    units = np.where(rms == 0, SCALE, rms)
    frames = np.concatenate((past[..., :motors], np.clip(delta / units[..., None, :], -4, 4)), axis=-1)
    return frames, units


def examples(observations, actions, rewards, history):
    motors = actions.shape[-1]
    changes = np.diff(observations, axis=1)
    raw = np.concatenate((actions, changes), axis=-1)
    padded = np.pad(raw[:, :-1], ((0, 0), (history, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, history, axis=1).swapaxes(-1, -2)
    frames, units = encode(windows, motors)
    normalized = changes / units * SCALE
    return (
        frames.reshape(-1, history, frames.shape[-1]),
        actions.reshape(-1, motors),
        normalized.reshape(-1, changes.shape[-1]),
    )


def append_raw(past, action, change):
    row = np.concatenate((action, change), axis=-1)
    previous = np.broadcast_to(past, (*row.shape[:-1], *past.shape[-2:]))
    return np.concatenate((previous[..., 1:, :], row[..., None, :]), axis=-2)


class LocalUnits:
    """Use the same encoding for training, online updates and every imagined step."""

    def __init__(self, model, method, seed):
        self.model = model
        self.learning = Plasticity(model, method, seed)

    def rollout(self, past, commands):
        deltas = []
        for action in commands.swapaxes(0, 1):
            frames, units = encode(past, action.shape[-1])
            delta = self.model.predict(frames, action) / SCALE * units
            past = append_raw(past, action, delta)
            deltas.append(delta)
        return np.stack(deltas, axis=1)

    def observe(self, past, action, change):
        frames, units = encode(past, len(action))
        self.learning.observe(frames, action, change / units * SCALE)


def evaluate(trained, method, init, commands, readings, starts):
    append = advance
    if method == "persistence":
        model = updater = None
    elif method == "linear":
        model = updater = drives.Linear()
    elif method == "original":
        model = deepcopy(trained[False])
        updater = Plasticity(model, "online", init)
    elif method in ("scratch", "deployment", "frozen", "local"):
        net = (
            PortPredictor(init, history=drives.HISTORY, width=drives.WIDTH)
            if method == "scratch"
            else deepcopy(trained[method != "deployment"])
        )
        model = updater = LocalUnits(net, "frozen" if method == "frozen" else "online", init)
        append = append_raw
    else:
        raise ValueError(f"Unknown method {method}")
    prediction = drives.rolling(model, updater, commands, readings, starts, HORIZONS, append=append)
    target = readings[starts[:, None] + HORIZONS]
    errors = np.sqrt(((prediction - target) ** 2).mean(0))
    return {str(k): float(v) for k, v in zip(HORIZONS, errors, strict=True)}


def measure(init, source, tanks):
    trained = {}
    for local in (False, True):
        model = PortPredictor(init, history=drives.HISTORY, width=drives.WIDTH)
        data = datasets(init, drives.EPISODES, shapes=SHAPES, prepare=examples if local else None)
        updates = train(model, data, init, epochs=drives.PASSES)
        trained[local] = model
    records = {name: drives.grid(u, z, 5) for name, (u, z) in drives.read_records(source).items()}
    records["tanks"] = read_tanks(tanks)
    rows = []
    for record, (u, z) in records.items():
        starts = np.arange(20, len(z) - HORIZONS[-1])
        rows.append(
            {
                "record": record,
                "starts": len(starts),
                "changes": len(u),
                "clipped": int((np.abs(np.diff(z)) > 4 * SCALE).sum()),
                "methods": {m: evaluate(trained, m, init, u, z, starts) for m in METHODS},
            }
        )
    return {"init": init, "parameters": sum(w.size for w in model.weights), "updates": updates, "trials": rows}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--source", type=Path, default=drives.ARCHIVE)
    parser.add_argument("--tanks", type=Path, default=TANKS)
    args = parser.parse_args()
    drives.read_records(args.source)
    read_tanks(args.tanks)
    run(
        args,
        [(i, args.source, args.tanks) for i in INITS],
        measure,
        drive_sha256=drives.SHA256,
        tanks_sha256=DIGEST,
        episodes=drives.EPISODES,
        epochs=drives.PASSES,
        shapes=SHAPES,
        horizons=HORIZONS.tolist(),
        methods=METHODS,
    )
