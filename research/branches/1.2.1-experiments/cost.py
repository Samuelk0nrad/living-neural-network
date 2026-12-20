"""One-core cost, including the world, in CPU milliseconds.

Run each brain in turn in look, seed 0. Repeat the sequence once. The "still"
policy times the stationary world with no brain. Learning includes start-up, the
decision tick and the first call to the world. Seeing begins on the next tick.
The distribution includes all ticks, including startup and occasional model fits.

    PYTHONPATH=. uv run python research/branches/1.2.1-experiments/cost.py MINUTES SPEC [SPEC ...]
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from lab.brains import load
from lab.life import Life, Phase, live


def run(life, spec):
    brain = None if spec == "still" else load(spec)(0)
    stamps = []

    def watch(*_):
        stamps.append(time.process_time_ns())

    start = time.process_time_ns()
    record = live(life, 0, brain=brain, policy="still" if brain is None else "brain", watch=watch)
    stop = time.process_time_ns()
    if record.error or record.faults:
        raise RuntimeError(record.error or f"{record.faults} bad commands")
    elapsed = np.diff([start, *stamps]) * 1e-6
    ticks = len(record.valence)
    eye = next(iter(getattr(brain, "eyes", {}).values()), None)
    row = {
        "ticks": ticks,
        "mean_ms": (stop - start) * 1e-6 / ticks,
        "p99_ms": float(np.percentile(elapsed, 99)),
        "max_ms": float(elapsed.max()),
        "over_20_ms": int(np.sum(elapsed > 20)),
    }
    if eye is not None:
        opened = int(eye.n) if eye.ready else None
        row.update(
            opened=opened,
            learning_ms=float(elapsed[:opened].mean()),
            seeing_ms=float(elapsed[opened:].mean()) if opened and opened < ticks else None,
        )
    return row


def main():
    minutes, specs = float(sys.argv[1]), sys.argv[2:]
    if minutes <= 0 or not specs:
        raise SystemExit("use a positive duration in minutes and at least one brain spec")
    life = Life("look", (Phase("scene", minutes),))
    records = {spec: [] for spec in specs}
    for _ in range(2):
        for spec in specs:
            row = run(life, spec)
            records[spec].append(row)
            print(f"{spec:28s} {row}", flush=True)
    out = Path(__file__).with_name("cost.json")
    draft = out.with_suffix(f".{os.getpid()}.tmp")
    data = {"life": life.name, "seed": 0, "minutes": minutes, "clock": "process_time_ns", "results": records}
    draft.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    draft.replace(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
