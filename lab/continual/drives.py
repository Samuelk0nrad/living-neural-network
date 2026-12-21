"""Evaluate the shared motion predictor on prerecorded coupled electric drive experiments."""

import csv
import hashlib
import io
import zipfile
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np

from .core import advance, train
from .data import SHAPES, datasets
from .plasticity import Plasticity
from .ports import PortPredictor
from .run import arguments, run

INITS = range(280, 286)
EPISODES, PASSES, HISTORY, WIDTH = 4096, 8, 8, 48
RECORDS = {"DATAPRBS.csv": ("1", "2", "3"), "DATAUNIF.csv": ("11", "12")}
ARCHIVE = Path(__file__).resolve().parents[1] / ".cache" / "continual" / "coupled-drives.zip"
SHA256 = "4379a002295891865ebbf9da15fd1ce253c4ba6586954db525ed6d63d8bb223e"
SAMPLE_MS = 20
HORIZONS = (100, 200, 400)
STRIDES = (5, 1)
STARTS = np.arange(100, 480, 5)  # Original file indices on both grids.
METHODS = ("persistence", "linear", "scratch", "scratch_slow", "frozen", "slow", "online")


def read_records(path):
    if not path.is_file():
        raise FileNotFoundError(f"Original recordings missing at {path}. See research/round-5/drives.md")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Expected the original coupled electric drives archive at {path}")
    records = {}
    with zipfile.ZipFile(path) as archive:
        for name, ids in RECORDS.items():
            with archive.open(name) as stream:
                rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="ascii")))
            for suffix in ids:
                pair = np.array([[float(r[prefix + suffix]) for prefix in ("u", "z")] for r in rows])
                if pair.shape != (500, 2) or not np.isfinite(pair).all():
                    raise ValueError(f"Invalid drive record {suffix}")
                records[suffix] = pair[:, 0] / 3, pair[:, 1]
    return records


def grid(volts, readings, stride):
    """Collapse only complete command holds. Never use a later measured output as input."""
    if stride not in STRIDES or len(readings) != len(volts):
        raise ValueError("Incompatible input and output timing")
    sampled = readings[::stride]
    held = volts[: (len(sampled) - 1) * stride].reshape(-1, stride)
    # The two varying-amplitude signals switch one sample early at index
    # 349. Average the command for those holds, preserving all other values.
    variable = np.any(held != held[:, :1], axis=1)
    commands = held[:, :1].copy()
    commands[variable, 0] = held[variable].mean(axis=1)
    return commands, sampled


class Linear:
    """Refit a regularized linear model to the predictor's actual input representation."""

    def __init__(self):
        self.rows = deque(maxlen=Plasticity.WINDOW)

    @staticmethod
    def features(history, command):
        return np.concatenate((history.ravel(), command, [1.0]))

    def observe(self, past, action, change):
        self.rows.append((self.features(past, action), float(change[0])))

    def rollout(self, past, commands):
        x, y = zip(*self.rows, strict=True)
        x = np.asarray(x)
        penalty = 0.01 * np.eye(x.shape[1])
        penalty[-1, -1] = 0
        fit = np.linalg.solve(x.T @ x + penalty, x.T @ y)
        predictions = []
        for action in commands[0]:
            change = np.array([self.features(past, action) @ fit])
            predictions.append(change)
            past = advance(past, action, change)
        return np.array([predictions])


def forecast(predictor, updater, commands, readings, stride):
    horizons = np.asarray(HORIZONS) // (stride * SAMPLE_MS)
    return rolling(predictor, updater, commands, readings, STARTS // stride, horizons)


def rolling(predictor, updater, commands, readings, starts, horizons, *, append=advance):
    """Issue a forecast without seeing any intermediate or final measured output."""
    starts = set(starts)
    past = np.zeros((HISTORY, 2))
    predicted = []
    for t, action in enumerate(commands):
        if t in starts:
            if predictor is None:
                changes = np.zeros(len(horizons))
            else:
                plan = commands[None, t : t + horizons[-1]]
                deltas = predictor.rollout(past, plan)[0, :, 0]
                changes = deltas.cumsum()[horizons - 1]
            predicted.append(readings[t] + changes)
        change = np.array([readings[t + 1] - readings[t]])
        if updater is not None:
            updater.observe(past, action, change)
        past = append(past, action, change)
    return np.stack(predicted)


def evaluate(trained, method, init, inputs, outputs, stride):
    """Each call gets private weights, activation history and fitting examples."""
    commands, readings = grid(inputs, outputs, stride)
    if method == "persistence":
        model = updater = None
    elif method == "linear":
        model = updater = Linear()
    else:
        model = PortPredictor(init, history=HISTORY, width=WIDTH) if method.startswith("scratch") else deepcopy(trained)
        mode = {"scratch": "online", "scratch_slow": "slow"}.get(method, method)
        updater = Plasticity(model, mode, init)
    prediction = forecast(model, updater, commands, readings, stride)
    targets = outputs[STARTS[:, None] + np.asarray(HORIZONS) // SAMPLE_MS]
    squared = (prediction - targets) ** 2
    periods = {"all": slice(None), "early": STARTS < 250, "late": STARTS >= 250}
    return {
        period: {str(h): float(np.sqrt(squared[index, j].mean())) for j, h in enumerate(HORIZONS)}
        for period, index in periods.items()
    }


def measure(init, path):
    records = read_records(path)
    model = PortPredictor(init, history=HISTORY, width=WIDTH)
    updates = train(model, datasets(init, EPISODES, shapes=SHAPES), init, epochs=PASSES)
    return {
        "init": init,
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "trials": [
            {
                "record": record,
                "interval_ms": stride * SAMPLE_MS,
                "methods": {m: evaluate(model, m, init, u, z, stride) for m in METHODS},
            }
            for record, (u, z) in records.items()
            for stride in STRIDES
        ],
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--source", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    read_records(args.source)
    run(
        args,
        [(i, args.source) for i in INITS],
        measure,
        sha256=SHA256,
        records=RECORDS,
        horizons=HORIZONS,
        intervals=[s * SAMPLE_MS for s in STRIDES],
        starts=len(STARTS),
        episodes=EPISODES,
        epochs=PASSES,
        shapes=SHAPES,
    )
