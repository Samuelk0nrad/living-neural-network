"""Measure unchanged parents with the same public starts as the four-device students."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .. import cold_scan
from .queue_four import encode, sha
from .study_plan import assignments

ROOT = Path(__file__).resolve().parents[4] / "research/round-12"
TRANSFER = {"seed": 2320000, "batch": 32, "history": 16, "steps": 64}
FLIGHT = {"seed": 2534500, "batch": 96, "seconds": 20, "channels": (12, 38), "tied": False, "device": "cpu", "pack": 1}


def files():
    return sorted({parent for _, _, parent, _ in assignments()}, key=lambda p: ("long_run-" not in p, p))


def measure(path):
    from .. import local_study, pulse, pulse_control, pulse_eval

    net = pulse.Packed([cold_scan._loop(path)])
    names = (pulse.Lesson("parent"),)
    shapes = local_study.VALIDATION
    act = pulse_control.evaluate(
        net, names, shapes=shapes, batch=TRANSFER["batch"], steps=TRANSFER["steps"], seed=TRANSFER["seed"] + 1, raw=True
    )
    response = pulse_eval.evaluate(
        net,
        names,
        shapes=shapes,
        batch=TRANSFER["batch"],
        history=TRANSFER["history"],
        seed=TRANSFER["seed"],
        horizon=1,
        tape_steps=TRANSFER["history"] + 8,
    )
    panel = cold_scan.score({"parent": path}, **FLIGHT)
    return {
        "weight": sha(path.read_bytes()),
        "control": {"act": act, "pulse1": response},
        "flight": list(cold_scan.summary(panel)),
    }, panel


def verify(panel, report, digest):
    from .. import screen_archive

    meta = cold_scan.validate(panel)
    expected = {
        "seed": FLIGHT["seed"],
        "batch": FLIGHT["batch"],
        "seconds": FLIGHT["seconds"],
        "channels": list(FLIGHT["channels"]),
        "modes": ["own"],
        "models": ["parent"],
        "weights": [digest],
        "metrics": list(cold_scan.METRICS),
        "pack": 1,
        "device": "cpu",
        "torch": meta["torch"],
    }
    if meta != expected or report["weight"] != digest or report["flight"] != list(cold_scan.summary(panel)):
        raise ValueError("Parent panel or weight mismatch")
    act = report["control"]["act"]
    screen_archive._control(act, ["parent"], TRANSFER["batch"])
    screen_archive._pulse(report["control"]["pulse1"], ["parent"], TRANSFER["batch"], {})
    return report


def load(directory, path):
    key = path.stem
    report = json.loads(gzip.decompress((directory / f"{key}.json.gz").read_bytes()))
    with np.load(directory / f"{key}.npz", allow_pickle=False) as panel:
        return verify(dict(panel), report, sha(path.read_bytes()))


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.part < args.parts:
        parser.error("Choose a zero-based partition")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    for name in files()[args.part :: args.parts]:
        path = ROOT / name
        report_file = args.out / (path.stem + ".json.gz")
        flights = args.out / (path.stem + ".npz")
        if not args.replay and (report_file.exists() or flights.exists()):
            raise FileExistsError(path.stem)
        report, panel = measure(path)
        verify(panel, report, sha(path.read_bytes()))
        if args.replay:
            with np.load(flights, allow_pickle=False) as archived:
                if any(not np.array_equal(v, archived[k]) for k, v in panel.items()):
                    raise ValueError(f"Different launch trajectories for {path}")
            if report != load(args.out, path):
                raise ValueError(f"Different transfer scores for {path}")
        else:
            with flights.open("xb") as stream:
                np.savez_compressed(stream, **panel)
            report_file.write_bytes(gzip.compress(encode(report), mtime=0))
        print("Replayed" if args.replay else "Measured", path.stem, flush=True)


if __name__ == "__main__":
    main()
