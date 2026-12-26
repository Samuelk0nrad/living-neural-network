"""Replay a single motor pulse on frozen histories and check the archived CSVs."""

import argparse
import csv
from collections import defaultdict
from copy import copy
from pathlib import Path

import numpy as np

from . import archive, cohort, consequence, flight_budget, policy

RESULTS = cohort.FOLDER / "probes" / "motor-count"
FITS = range(1240, 1249)
COUNTS = (1, 2, 3, 4, 8, 16)
HISTORIES, SENSORS, WARMUP = 32, 4, 12
METRICS = ("sensor", "own1", "peer1", "own2", "peer2")
SENSOR_TOL = 2e-6
MOTOR_TOL = 2e-5


class Tape:
    """Fixed external inputs, including both packets after the intervention."""

    def __init__(self):
        rng = np.random.default_rng(6006)

        def draw(shape, limit):
            return rng.uniform(-limit, limit, shape).astype(np.float32)

        steps = WARMUP + 2
        self.x = draw((HISTORIES, SENSORS), 0.6) + draw((steps, HISTORIES, SENSORS), 0.045).cumsum(axis=0)
        self.reward = draw((HISTORIES,), 0.5) + draw((steps, HISTORIES), 0.03).cumsum(axis=0)
        self.command = draw((steps, HISTORIES, max(COUNTS)), 1.0)
        self.command[0] = 0
        self.noise = draw((steps // 2, HISTORIES, max(COUNTS)), 1.0).repeat(2, axis=0)

    def warm(self, net, motors):
        stream = policy.Stream(net, SENSORS, motors, range(HISTORIES))
        for t in range(WARMUP):
            if t:
                stream.issue(self.command[t, :, :motors])
            stream.receive(self.x[t], self.reward[t], elapsed=0.5, noise=self.noise[t, :, :motors])
        return stream

    def pulse(self, stream, columns, *, coherent=False):
        """Difference a private forecast and two packet updates with subsequent commands clamped."""
        targets = columns == 0 if coherent else np.arange(len(columns)) == 0

        def branch(value):
            # issue and receive replace the stream's arrays. Supplying noise avoids advancing its RNGs.
            state = copy(stream)
            command = self.command[-2][:, columns].copy()
            command[:, targets] = value
            sensor = state.forecast(command)[0]
            state.issue(command)
            first = state.receive(self.x[-2], self.reward[-2], elapsed=0.5, noise=self.noise[-2][:, columns])
            state.issue(self.command[-1][:, columns])
            second = state.receive(self.x[-1], self.reward[-1], elapsed=0.5, noise=self.noise[-1][:, columns])
            return sensor, first, second

        high, low = branch(0.5), branch(-0.5)
        sensor, first, second = (a.astype(float) - b for a, b in zip(high, low, strict=True))
        if np.any(first[:, ~targets]):
            raise ValueError("An unpulsed motor changed at the first update")
        return {
            "sensor": sensor,
            "own1": first[:, 0],
            "peer1": first[:, 1:2],
            "own2": second[:, 0],
            "peer2": second[:, 1:2],
        }


def replicate(base, columns):
    """Tile the actual warmed columns so a different matrix shape cannot perturb warmup."""
    state = copy(base)
    state.h = base.h[:, :, columns, :].copy()
    state.out = base.out[:, :, columns, :].copy()
    state.noise, state.u, state.proposal = (a[:, columns].copy() for a in (base.noise, base.u, base.proposal))
    return state


def identity_error(actual, expected, tolerance):
    error = float(np.max(np.abs(actual - expected)))
    if not error < tolerance:
        raise ValueError(f"Pointwise error {error} exceeds the replication tolerance {tolerance}")
    return error


def measure(net, tape):
    base = tape.warm(net, 2)
    reference = tape.pulse(base, np.arange(2))
    for panel in ("repeated", "coherent", "independent"):
        for motors in COUNTS:
            columns = np.arange(motors)
            if panel == "independent":
                stream = base if motors == 2 else tape.warm(net, motors)
            elif motors % 2:
                continue
            else:
                columns %= 2
                stream = replicate(base, columns)
            delta = tape.pulse(stream, columns, coherent=panel == "coherent")
            own_error = sensor_error = None
            if panel != "independent":
                own_error = identity_error(delta["own1"], reference["own1"], MOTOR_TOL)
                if panel == "coherent":
                    sensor_error = identity_error(delta["sensor"], reference["sensor"], SENSOR_TOL)
                    for key in ("own2", "peer2"):
                        identity_error(delta[key], reference[key], MOTOR_TOL)
                elif net.query == "single":
                    sensor_error = identity_error(delta["sensor"], reference["sensor"] * (2 / motors), SENSOR_TOL)
            rms = {k: float(np.sqrt(np.mean(v**2))) if v.size else None for k, v in delta.items()}
            if any(v is not None and not np.isfinite(v) for v in rms.values()):
                raise ValueError("Nonfinite pulse response")
            yield {
                "panel": panel,
                "motors": motors,
                **rms,
                "own_identity_max_error": own_error,
                "sensor_identity_max_error": sensor_error,
            }


def summarize(rows):
    """Average fit-level RMS responses, leaving both peer fields blank for a single motor."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["panel"], row["motors"]].append(row)
    for (family, panel, motors), group in groups.items():
        means = {k: float(np.mean([r[k] for r in group])) if group[0][k] is not None else None for k in METRICS}
        yield {"family": family, "panel": panel, "motors": motors, **means}


def evaluate():
    tape = Tape()
    files, rows = [], []
    for family, query, path in (
        ("long_run", "single", flight_budget.path),
        ("paired", "joint", consequence.SERIES["combined"].path),
    ):
        for fit in FITS:
            source = path(family, fit)
            net, meta = policy.load(source)
            recipe = meta["recipe"]
            if net.query != query or recipe["seed"] != fit or not net.attention or net.width != 128:
                raise ValueError(f"Unexpected checkpoint {source}")
            files.append(
                {
                    "file": source.relative_to(cohort.FOLDER.parents[1]).as_posix(),
                    "sha256": archive.digest(source),
                    "query": query,
                    "clock": recipe["clock"],
                    "layouts": recipe["layouts"],
                }
            )
            rows.extend({"family": family, "fit": fit, "query": query, **result} for result in measure(net, tape))
    return {"checkpoints.csv": files, "by_fit.csv": rows, "summary.csv": list(summarize(rows))}


def save(folder, tables):
    folder.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (folder / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def check(folder, tables):
    """Compare every field, allowing for floating-point variation across CPU implementations."""
    tolerances = {"own_identity_max_error": MOTOR_TOL, "sensor_identity_max_error": SENSOR_TOL, "peer1": 0.0}
    for name, rows in tables.items():
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            fields = list(rows[0])
            if next(reader, None) != fields:
                raise ValueError(f"Unexpected header in {name}")
            saved = list(reader)
        if len(saved) != len(rows):
            raise ValueError(f"Unexpected row count in {name}")
        for line, (record, row) in enumerate(zip(saved, rows, strict=True), 2):
            for key, cell in zip(fields, record, strict=True):
                value = row[key]
                if isinstance(value, float):
                    number = float(cell)
                    matches = number >= 0 and abs(number - value) <= tolerances.get(key, 1e-6)
                else:
                    matches = cell == ("" if value is None else str(value))
                if not matches:
                    raise ValueError(f"{name} line {line}, {key} has {cell!r}, replay gave {value!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write CSVs to a new directory instead of checking the archive")
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        parser.error("--out must be a new directory")
    tables = evaluate()
    if args.out is None:
        check(RESULTS, tables)
        print(f"Matched {RESULTS}")
    else:
        save(args.out, tables)
        print(f"Wrote {args.out}")
    for name, rows in tables.items():
        print(name, len(rows), "rows")
    for key in ("sensor_identity_max_error", "own_identity_max_error"):
        print(key, max(r[key] for r in tables["by_fit.csv"] if r[key] is not None))


if __name__ == "__main__":
    main()
