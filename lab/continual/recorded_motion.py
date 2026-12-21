"""Replay recorded drive commands through the frozen motion predictors from the viewer."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..transfer.model import SCALE
from . import demo, drives, file_trials, transfer_results
from .plasticity import Plasticity
from .run import arguments, run

FILES = {"candidate": 460, "immediate": 380, "selected": 341}
SOURCE = transfer_results.FOLDER / "data" / "recordings.json"
ENDPOINT = 400 // drives.SAMPLE_MS
STARTS = drives.STARTS
ALIGNED = STARTS % ENDPOINT == 0
METHODS = ("frozen", "persistence", "trend", "linear", "hold")


def grid(inputs, outputs, stride):
    """Keep observed endpoints. Average only the voltage within a complete interval."""
    inputs, outputs = np.asarray(inputs, dtype=float), np.asarray(outputs, dtype=float)
    if stride not in (4, 5) or not inputs.size or inputs.ndim != 1 or outputs.shape != inputs.shape:
        raise ValueError("Expected paired drive samples at a supported cadence")
    readings = outputs[::stride]
    blocks = inputs[: (len(readings) - 1) * stride].reshape(-1, stride)
    mixed = np.any(blocks != blocks[:, :1], axis=1)
    commands = blocks[:, :1].copy()
    commands[mixed, 0] = blocks[mixed].mean(axis=1)
    return commands, readings, mixed


class Hold:
    """Control for command information. Keep the last completed block's voltage."""

    def __init__(self, dynamics):
        self.dynamics = dynamics

    def rollout(self, past, commands):
        return self.dynamics.rollout(past, np.full_like(commands, past[-1, 0]))


def forecasts(dynamics, inputs, outputs, stride):
    """Rebuild the native history ending exactly at each common physical origin.

    Each grid phase starts independently. Only the linear baseline fits to
    completed transitions. All rollouts use predictions until the endpoint.
    """
    if stride not in (4, 5) or len(inputs) <= STARTS[-1] + ENDPOINT:
        raise ValueError("Need complete measurement windows through 9.9 s")
    steps = np.array([1, 2, ENDPOINT // stride])
    predictions = {key: np.empty((len(STARTS), len(steps))) for key in METHODS}
    varying = clipped = 0
    for phase in np.unique(STARTS % stride):
        rows = np.flatnonzero(STARTS % stride == phase)
        starts = STARTS[rows] // stride
        commands, speed, mixed = grid(inputs[phase:], outputs[phase:], stride)
        plan = starts[:, None] + np.arange(steps[-1])
        history = starts[:, None] + np.arange(-drives.HISTORY, 0)
        varying += int(mixed[plan].sum())
        clipped += int((abs(np.diff(speed)[history]) > 4 * SCALE).sum())
        current = speed[starts, None]
        predictions["persistence"][rows] = current
        predictions["trend"][rows] = current + steps * (current - speed[starts - 1, None])
        linear = drives.Linear()
        for key, model, updater in (
            ("frozen", dynamics, None),
            ("hold", Hold(dynamics), None),
            ("linear", linear, linear),
        ):
            predictions[key][rows] = drives.rolling(model, updater, commands, speed, starts, steps)
    return predictions, varying, clipped


def evaluate(dynamics, inputs, outputs, stride):
    predictions, varying, clipped = forecasts(dynamics, inputs, outputs, stride)
    target = outputs[STARTS[:, None] + np.array([stride, 2 * stride, ENDPOINT])]
    squared = {name: (p - target) ** 2 for name, p in predictions.items()}
    return {
        "mixed_plan_blocks": varying,
        "clipped_history_blocks": clipped,
        "rmse": {name: np.sqrt(errors.mean(axis=0)).tolist() for name, errors in squared.items()},
        "aligned_400": {name: float(np.sqrt(errors[ALIGNED, -1].mean())) for name, errors in squared.items()},
        "rms_difference_400": {
            name: float(np.sqrt(np.mean((predictions["frozen"][:, -1] - predictions[name][:, -1]) ** 2)))
            for name in ("persistence", "hold")
        },
    }


def measure(case, source):
    records = drives.read_records(source)
    filename, (_, stride, _, _) = file_trials.FILES[FILES[case]]
    path = transfer_results.FOLDER / filename
    net = demo.load(path, centered=True)
    for weight in net.weights:
        weight.setflags(write=False)
    return {
        "case": case,
        "checkpoint": filename,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "horizons_ms": [stride * drives.SAMPLE_MS, 2 * stride * drives.SAMPLE_MS, ENDPOINT * drives.SAMPLE_MS],
        "motion_weights": sum(w.size for w in net.dynamics.weights),
        "trials": [{"record": name, **evaluate(net.dynamics, u, z, stride)} for name, (u, z) in records.items()],
    }


def report(raw):
    """Compare record-level errors, weighting each recording equally."""
    records = [key for group in drives.RECORDS.values() for key in group]
    if (
        raw["drive_sha256"] != drives.SHA256
        or raw["sample_ms"] != drives.SAMPLE_MS
        or raw["origins"] != STARTS.tolist()
        or raw["aligned_origins"] != STARTS[ALIGNED].tolist()
        or raw["history"] != drives.HISTORY
        or raw["linear_window"] != Plasticity.WINDOW
        or [r["case"] for r in raw["runs"]] != list(FILES)
    ):
        raise ValueError("Unexpected drive comparison")
    lines = [
        "| Checkpoint | Horizon (ms) | Frozen | Last speed | Last slope | Linear fit | Hold voltage |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in raw["runs"]:
        filename, (_, stride, _, _) = file_trials.FILES[FILES[row["case"]]]
        interval = stride * drives.SAMPLE_MS
        if (
            row["checkpoint"] != filename
            or row["horizons_ms"] != [interval, 2 * interval, 400]
            or [t["record"] for t in row["trials"]] != records
            or row["sha256"] != hashlib.sha256((transfer_results.FOLDER / filename).read_bytes()).hexdigest()
        ):
            raise ValueError("Unexpected checkpoint, interval or drive record")
        for j, horizon in enumerate((*row["horizons_ms"], "400 aligned")):
            fields = [f"Fit {FILES[row['case']]} · {interval} ms", str(horizon)]
            for name in METHODS:
                errors = [t["rmse"][name][j] if j < 3 else t["aligned_400"][name] for t in row["trials"]]
                if not all(np.isfinite(v) and v >= 0 for v in errors):
                    raise ValueError("Invalid prediction error")
                fields.append(f"{np.mean(errors):.4f}")
            lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            "### Matched 400 ms endpoints by record",
            "",
            "| Input | Last speed | Fit 460 | Hold 460 | Fit 380 | Hold 380 | Fit 341 | Hold 341 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, record in enumerate(records):
        pair = [r["trials"][i]["rmse"] for r in raw["runs"]]
        if any(p["persistence"][-1] != pair[0]["persistence"][-1] for p in pair[1:]):
            raise ValueError("Unmatched physical forecast endpoints")
        fields = [record, f"{pair[0]['persistence'][-1]:.4f}"]
        fields.extend(f"{data[name][-1]:.4f}" for data in pair for name in ("frozen", "hold"))
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            "### Magnitude of speed changes over 400 ms",
            "",
            "| Checkpoint | Measured change | Predicted change | Effect of providing the voltage plan |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in raw["runs"]:
        actual = np.mean([t["rmse"]["persistence"][-1] for t in row["trials"]])
        fields = [f"Fit {FILES[row['case']]} · {row['horizons_ms'][0]} ms", f"{actual:.4f}"]
        for name in ("persistence", "hold"):
            rms = np.mean([t["rms_difference_400"][name] for t in row["trials"]])
            fields.append(f"{rms:.4f}")
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--source", type=Path, default=drives.ARCHIVE)
    parser.add_argument("--report-only", action="store_true", help="Print tables from recorded errors")
    args = parser.parse_args()
    if not 1 <= args.jobs <= len(FILES):
        parser.error(f"Choose between one and {len(FILES)} workers")
    if not args.report_only:
        run(
            args,
            [(case, args.source) for case in FILES],
            measure,
            drive_sha256=drives.SHA256,
            sample_ms=drives.SAMPLE_MS,
            origins=STARTS.tolist(),
            aligned_origins=STARTS[ALIGNED].tolist(),
            history=drives.HISTORY,
            linear_window=Plasticity.WINDOW,
        )
    print(report(json.loads(args.output.read_text())))
