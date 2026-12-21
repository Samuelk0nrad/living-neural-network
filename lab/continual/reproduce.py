"""Recreate published measurements in a fresh directory, without changing the saved study."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .results import DATA, FOLDER, read

COMMANDS = {
    "wire-confirm": ("wire_path", "--confirm"),
    **{k: ("memory", "--screen", k) for k in ("rules", "rates", "retention", "recurrent", "gated")},
    **{k: ("followup", "--study", k) for k in ("extra", "progression")},
    **{"switch-" + k: ("switch_training", "--study", k) for k in ("returns", "arrivals")},
    **{
        k.replace("_", "-"): (k,)
        for k in (
            "generalize",
            "objective",
            "condition",
            "scale",
            "confirm_memory",
            "confirm_control",
            "confirm_scale",
            "mixed",
            "channels",
            "relevance",
            "alignment",
            "units",
            "joint",
            "memory_probe",
            "wire_probe",
            "meta_fit",
            "branches",
            "multistep",
            "action_effect",
            "cadence",
            "balanced",
            "mixed_horizon",
            "stream",
            "fresh",
            "center_check",
            "wire_path",
            "delay_check",
            "delay_path",
            "ring",
            "assignment",
            "episode_replay",
            "reward_space",
            "drives",
            "signal_scale",
            "candidates",
            "motor_switch",
            "center_path",
        )
    },
}


def execute(module, *args):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    subprocess.run(
        [sys.executable, "-W", "error", "-m", "lab.continual." + module, *args],
        cwd=FOLDER.parents[1],
        env=env,
        check=True,
    )


def compare(actual, expected):
    if actual.read_bytes() != expected.read_bytes():
        raise SystemExit(f"Files differ. Compare {actual} with {expected}")
    print(f"Matched {expected.name}", flush=True)


def demos(work):
    for filename, record, flags in (
        ("motion-0.npz", "decision.json", ()),
        ("centered-motion-200.npz", "centered-decision.json", ("--centered",)),
        ("switch-gru-0.npz", "lifetime.json", ("--recurrent",)),
        ("wire-gru-70.npz", "wire-decision.json", ("--joint", "--body", "arm")),
    ):
        execute("demo", *flags, "--train-to", work / filename, "--output", work / record)
        compare(work / filename, FOLDER / filename)
    compare(work / "decision.json", DATA / "decision.json")
    compare(work / "centered-decision.json", DATA / "centered-decision.json")
    compare(work / "wire-decision.json", DATA / "wire-decision.json")
    expected = next(
        life
        for run in read("switch-returns")["runs"]
        for life in run["lives"]
        if life["seed"] == 3000 and life["method"] == "slow"
    )
    if json.loads((work / "lifetime.json").read_text())["visits"] != expected["visits"]:
        raise SystemExit(f"The recurrent lifetime differs. See {work / 'lifetime.json'}")
    print("Matched the six recurrent visits", flush=True)
    execute("demo", "--joint", "--weights", work / "wire-gru-70.npz", "--output", work / "joint-life.json")
    joint = next(
        life
        for run in read("joint")["runs"]
        if run["learned"] and run["switched"]
        for life in run["lives"]
        if life["seed"] == 14000 and life["method"] == "slow"
    )
    if json.loads((work / "joint-life.json").read_text())["visits"] != joint["visits"]:
        raise SystemExit(f"The joint lifetime differs. See {work / 'joint-life.json'}")
    print("Matched the six joint visits", flush=True)
    execute("demo", "--joint", "--timeline", "--weights", work / "wire-gru-70.npz", "--output", work / "wire-life.json")
    compare(work / "wire-life.json", DATA / "wire-life.json")
    execute("rover_replay", "--train-to", work, "--output", work / "rover-life.json")
    for archive in ("fixed-switch-170.npz", "wire-switch-170.npz"):
        compare(work / archive, FOLDER / archive)
    compare(work / "rover-life.json", DATA / "rover-life.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", default=1, type=int, help="Maximum concurrent processes in each study")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=(*COMMANDS, "demos"),
        help="Default runs the simulator studies and demos. Select drives or signal-scale to use external recordings.",
    )
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    cache = FOLDER.parents[1] / "lab" / ".cache"
    cache.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="round-5-", dir=cache))
    print(f"New files in {work}", flush=True)
    default = [name for name in COMMANDS if name not in ("drives", "signal-scale")]
    for name in args.only or [*default, "demos"]:
        if name == "demos":
            demos(work)
        else:
            module, *flags = COMMANDS[name]
            path = work / (name + ".json")
            print(f"Reproducing {name}", flush=True)
            archives = []
            if name in ("wire-confirm", "candidates"):
                archives = ["wire-mixed-230.npz" if name == "wire-confirm" else "centered-motion-310.npz"]
                flags.extend(("--archive", work / archives[0]))
            elif name == "motor-switch":
                archives = ["centered-motion-300.npz", "motor-switch-300.npz"]
                flags.extend(("--archive", work))
            elif name == "center-path":
                archives = ["center-path-320.npz", "center-teacher-320.npz"]
                flags.extend(("--archive", work / archives[0], "--teacher-archive", work / archives[1]))
            execute(module, *flags, "--jobs", str(args.jobs), "--output", path)
            for archive in archives:
                compare(work / archive, FOLDER / archive)
            compare(path, DATA / path.name)
    execute("report", "--check")


if __name__ == "__main__":
    main()
