"""Run independent flight measurements from the repository root, one process at a time.

    PYTHONPATH=. uv run python research/branches/1.3.1-experiments/matrix.py DIR flights controls

Each successful measurement is atomically saved and skipped when the same
command is repeated in DIR. Use an empty directory for a fresh experiment.
This runs measuring scripts only. It never writes to the bench results.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SEEDS = (0, 1, 2)
OPTIONS = {
    "noquestion": "question=0",
    "fixedreach": "reach=0.3,reach_min=0.3",
    "nomiss": "lost=1e9",
    "noblend": "blend=1.0",
    "held": "family_from='held'",
    "nointegral": "integral=0",
    "nosmooth": "smooth=1",
}


def flight(tag, spec, course, seed, minutes=20, *extra):
    return f"{tag}-{course}-{seed}", ["fly.py", spec, course, str(minutes), str(seed),
                                     "1" if minutes == 10 or tag == "planner" else "2", *extra]


def entries(group):
    if group in ("tumble", "steady", "planner"):
        spec = "reflex2" if group == "planner" else f"reflex2:inner='{group}'"
        for course in ("open", "mixed"):
            for seed in SEEDS:
                extra = []
                if group == "planner" and course == "open":
                    extra = ["--audit", "10", "--requests", "6"]
                if group == "tumble" and course == "open":
                    extra = ["--coast", "60", "--sustain"]
                yield flight(group, spec, course, seed, 20, *extra)
    elif group == "controls":
        for tag, options in OPTIONS.items():
            for seed in SEEDS:
                extra = ["--coast", "60"] if tag == "nointegral" else []
                yield flight(tag, f"reflex2:{options},inner='tumble'", "open", seed, 20, *extra)
        for seed in SEEDS:
            yield flight("parent", "reflex:inner='tumble'", "open", seed, 20, "--coast", "60")
    elif group == "question":
        for seed in SEEDS:
            yield flight("planner-noquestion", "reflex2:question=0", "open", seed, 10)
    elif group == "requests":
        for tag in ("held", "noblend"):
            for seed in SEEDS:
                yield f"request-{tag}-{seed}", ["requests.py", f"reflex2:{OPTIONS[tag]}", str(seed), "6", "1", "full"]
    elif group == "cost":
        yield "cost", ["cost.py", "pilot", "0", "1"]
    elif group == "flights":
        for pilot in ("tumble", "planner", "steady"):
            yield from entries(pilot)
    else:
        raise ValueError(f"unknown group {group}")


def run(directory, label, command):
    target = directory / f"{label}.log"
    if target.exists() and target.stat().st_size:
        return
    draft = target.with_suffix(".log.part")
    print(f"{time.strftime('%H:%M:%S')} {label}", flush=True)
    with draft.open("w") as out:
        subprocess.run([sys.executable, "-u", HERE / command[0], *command[1:]], check=True,
                       stdout=out, stderr=subprocess.STDOUT)
    draft.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("groups", nargs="+", choices=("flights", "tumble", "planner", "steady",
                                                     "controls", "question", "requests", "cost"))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for group in args.groups:
        for label, command in entries(group):
            run(args.directory, label, command)
