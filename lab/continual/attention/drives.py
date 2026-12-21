"""Replay the two coupled-drive test tails without updating weights or refreshing measurements."""

import json
import zipfile
from pathlib import Path

import numpy as np

from ...transfer.model import SCALE
from .. import demo, drives, file_trials, recorded_motion
from ..run import arguments, run

SOURCE = file_trials.FOLDER.parent / "round-7" / "data" / "drives.json"
RECORDS = drives.RECORDS["DATAUNIF.csv"]
TRAIN, LENGTH = 400, 500
STARTS = (410, 404)  # First scored sample, zero-based. Loader and paper, respectively.
HORIZONS = (400, 800, 1200, 1600)
SHUFFLES, SEED = 64, 701
SETTINGS = {
    "drive_sha256": drives.SHA256,
    "sample_ms": drives.SAMPLE_MS,
    "history": drives.HISTORY,
    "training_samples": TRAIN,
    "first_scored": list(STARTS),
    "matched_ms": list(HORIZONS),
    "shuffles": SHUFFLES,
    "shuffle_seed": SEED,
}


def records(path):
    """Read only the four full-precision MATLAB v4 vectors in the verified archive."""
    if file_trials.fingerprint(path) != drives.SHA256:
        raise ValueError("Expected the original coupled electric drives archive")
    with zipfile.ZipFile(path) as archive:
        data = archive.read("DATAUNIF.MAT")
    # Each vector has five int32 header fields, four name bytes (including
    # the terminator), and 500 little-endian real doubles. No SciPy required.
    rows = np.frombuffer(data, dtype=[("header", "<i4", 5), ("name", "S4"), ("values", "<f8", LENGTH)])
    if rows["name"].tolist() != [b"u11", b"u12", b"z11", b"z12"] or not np.all(rows["header"] == [0, LENGTH, 1, 0, 4]):
        raise ValueError("Unexpected DATAUNIF.MAT layout")
    return {key: (rows["values"][i] / 3, rows["values"][i + 2]) for i, key in enumerate(RECORDS)}


def forecast(model, inputs, observed, stride):
    """Predict all remaining ticks by interleaving independent native-rate trajectories.

    The last observed sample for a phase is its forecast origin. No measured
    output inside the scored tail is available to this function. The shuffle
    control permutes the known full plan, never the measured history.
    """
    start = len(observed)
    if start not in STARTS or stride not in (4, 5) or np.shape(inputs) != (LENGTH,) or np.shape(observed) != (start,):
        raise ValueError("Expected a complete input record and a supported measured prefix and clock")
    predictions = np.empty((2 + SHUFFLES, LENGTH - start))
    phase_last = np.empty(LENGTH - start)
    recent_mean = np.empty_like(phase_last)
    mixed = clipped = 0
    for offset in range(stride):
        origin = start - stride + offset
        begin = origin - drives.HISTORY * stride
        previous, speed, _ = recorded_motion.grid(inputs[begin : origin + 1], observed[begin : origin + 1], stride)
        scaled = np.diff(speed) / SCALE
        clipped += int((abs(scaled) > 4).sum())
        past = np.column_stack((previous, scaled.clip(-4, 4)))

        # The command at i drives i -> i+1. Stop before each phase's last
        # endpoint, so even the final forecast never uses command 499.
        n = len(phase_last[offset::stride])
        blocks = inputs[origin : origin + n * stride].reshape(n, stride)
        changed = np.any(blocks != blocks[:, :1], axis=1)
        mixed += int(changed.sum())
        commands = blocks[:, 0].copy()
        commands[changed] = blocks[changed].mean(axis=1)
        rng = np.random.default_rng([SEED, start, stride, offset])
        shuffled = rng.permuted(np.broadcast_to(commands, (SHUFFLES, n)), axis=1)
        plans = np.vstack((commands, np.full(n, previous[-1, 0]), shuffled))
        changes = model.rollout(past, plans[:, :, None])[:, :, 0]
        predictions[:, offset::stride] = observed[origin] + changes.cumsum(axis=1)
        phase_last[offset::stride] = observed[origin]
        # Give the short baseline exactly the model's clipped changes and
        # the same absolute origin. Reconstruct nine readings going back.
        backward = np.cumsum(past[::-1, 1]) * SCALE
        recent_mean[offset::stride] = observed[origin] - backward.sum() / (drives.HISTORY + 1)
    return predictions, phase_last, recent_mean, mixed, clipped


def evaluate(model, inputs, speed, stride, start):
    paths, phase_last, recent_mean, mixed, clipped = forecast(model, inputs, speed[:start], stride)
    target = speed[start:]

    def rmse(values):
        return float(np.sqrt(np.mean((values - target) ** 2)))

    plan, hold = paths[:2]
    shuffled = paths[2:]
    ordered_error = rmse(plan)
    # Each common horizon is an integer multiple of both native intervals
    # and follows from the same final permitted observation at start - 1.
    matched = np.array(HORIZONS) // drives.SAMPLE_MS - 1
    return {
        "first_scored": start,
        "mixed_plan_blocks": mixed,
        "clipped_history_blocks": clipped,
        "rmse": {
            "plan": ordered_error,
            "hold": rmse(hold),
            "shuffle": rmse(shuffled),
            "last": rmse(speed[start - 1]),
            "phase_last": rmse(phase_last),
            "recent": rmse(recent_mean),
            "mean": rmse(speed[:TRAIN].mean()),
        },
        "shuffles_better": int((np.sqrt(np.mean((shuffled - target) ** 2, axis=1)) < ordered_error).sum()),
        "matched": {
            "target": target[matched].tolist(),
            "plan": plan[matched].tolist(),
            "hold": hold[matched].tolist(),
            "last": float(speed[start - 1]),
            "recent": float(recent_mean[matched[0]]),
        },
    }


def measure(init, source):
    filename, (_, stride, _, _) = file_trials.FILES[init]
    path = file_trials.FOLDER / filename
    net = demo.load(path, centered=True)
    for weight in net.weights:
        weight.setflags(write=False)
    data = records(source)
    return {
        "fit": init,
        "checkpoint": filename,
        "sha256": file_trials.fingerprint(path),
        "stride": stride,
        "trials": [
            {"record": record, **evaluate(net.dynamics, *data[record], stride, start)}
            for start in STARTS
            for record in RECORDS
        ],
    }


def report(raw):
    """Tables with the two amplitudes and initialization rules kept separate."""
    runs = raw["runs"]
    if any(raw[key] != value for key, value in SETTINGS.items()) or [r["fit"] for r in runs] != list(
        recorded_motion.FILES.values()
    ):
        raise ValueError("Unexpected forecast comparison")
    expected = [(start, name) for start in STARTS for name in RECORDS]
    for row in runs:
        name, (_, stride, _, _) = file_trials.FILES[row["fit"]]
        if (
            row["checkpoint"] != name
            or row["sha256"] != file_trials.fingerprint(file_trials.FOLDER / name)
            or row["stride"] != stride
            or [(t["first_scored"], t["record"]) for t in row["trials"]] != expected
        ):
            raise ValueError("Unexpected file, timing or recording")

    lines = [
        f"| First | Record | Fit | Plan | Hold | Shuffle | Better / {SHUFFLES} | Last | Phase last | Recent | Mean |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    common = [
        "| First | Record | Fit | Plan | Hold | Last | Recent |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, (start, record) in enumerate(expected):
        reference = runs[0]["trials"][i]
        for row in runs:
            trial = row["trials"][i]
            matched, errors = trial["matched"], trial["rmse"]
            if (
                any(matched[key] != reference["matched"][key] for key in ("target", "last"))
                or any(errors[key] != reference["rmse"][key] for key in ("last", "mean"))
                or any(np.shape(matched[k]) != (len(HORIZONS),) for k in ("target", "plan", "hold"))
                or not all(np.isfinite(v).all() for v in matched.values())
                or not all(np.isfinite(v) and v >= 0 for v in errors.values())
                or not 0 <= trial["shuffles_better"] <= SHUFFLES
            ):
                raise ValueError("Mismatched targets or invalid errors")
            fields = [str(start), record, str(row["fit"])]
            short = fields + [f"{errors[k]:.4f}" for k in ("plan", "hold", "shuffle")]
            short.append(str(trial["shuffles_better"]))
            short.extend(f"{errors[k]:.4f}" for k in ("last", "phase_last", "recent", "mean"))
            lines.append("| " + " | ".join(short) + " |")
            for key in ("plan", "hold", "last", "recent"):
                delta = np.asarray(matched[key]) - matched["target"]
                fields.append(f"{np.sqrt(np.mean(delta**2)):.4f}")
            common.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines), "\n".join(common)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--source", type=Path, default=drives.ARCHIVE)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        run(args, [(i, args.source) for i in recorded_motion.FILES.values()], measure, **SETTINGS)
    print(*report(json.loads(args.output.read_text())), sep="\n\n")
