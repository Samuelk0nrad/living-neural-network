"""Choose on familiar starts, then commit a single file before the one-shot rehearsal."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .. import ring
from . import archive, cohort, flight, guards, preference
from . import demo_training as study
from . import demo_trials as trials

RECIPE = study.ROOT / "recipe.json"
LOCK = study.ROOT / "selection.json"
RETAIN = ("rover", "tracker", "polar", "tanks")


def metrics(records):
    """Report each constraint separately. The timing audit never enters selection."""
    native, goals = records["native"], records["goals"]
    body_scores = native[..., archive.RESULTS.index("mean")]
    steady = dict(zip(archive.BODIES, body_scores.mean(axis=(1, 2)).tolist(), strict=True))
    plane = native[archive.BODIES.index(flight.BODY)]
    tracker = records["tracker"].mean(axis=0)
    late = goals[..., preference.WINDOWS.index("last_ten")]
    slide = late[:, ring.FAMILIES.index("slide")]
    current, previous = slide.T
    single = records["single"][..., 1:].mean(axis=0)
    return {
        "native": steady,
        "others": float(np.mean([v for k, v in steady.items() if k != flight.BODY])),
        "flight": plane[..., 0].mean(axis=1).tolist(),
        "clear": (plane[..., 3] == 0).mean(axis=1).tolist(),
        "tracker": dict(zip(guards.SWITCH, tracker.tolist(), strict=True)),
        "single": dict(zip(trials.WIRES, single.tolist(), strict=True)),
        "goals": float(late[:, :, 0].mean()),
        "slider": float(current.mean()),
        "previous": float(previous.mean()),
        "advantage": float((current - previous).mean()),
    }


def assess(candidate, reference):
    """Apply the precommitted thresholds, including the pre-pilot one-wire amendment."""
    single = {
        b: float(np.mean(candidate["single"][b])) - (float(np.mean(reference["single"][b])) - 0.10)
        for b in trials.WIRES
    }
    retained = {b: candidate["native"][b] - (reference["native"][b] - 0.05) for b in RETAIN}
    retained["others"] = candidate["others"] - (reference["others"] - 0.05)
    track = candidate["tracker"]
    margins = {
        "bodies": min(*retained.values(), *single.values()),
        "feedback": min(
            candidate["goals"] - (reference["goals"] - 0.05), candidate["slider"] - 0.50, candidate["advantage"] - 0.50
        ),
        "tracker": min(track["steady_early"] - 0.50, track["early"] - 0.80 * track["steady_early"]),
        "flight": min(*candidate["flight"], *candidate["clear"]) - 0.50,
    }
    return {
        "metrics": candidate,
        "retained": retained,
        "one_wire": single,
        "margins": margins,
        "eligible": min(margins["bodies"], margins["feedback"]) >= 0,
        "worst": min(margins.values()),
        "mean_flight": float(np.mean(candidate["flight"])),
    }


def rank(results, *, final):
    # max() keeps the first file on a complete tie.
    candidates = (*study.PILOTS, *study.FINAL) if final else study.PILOTS
    choices = [k for k in candidates if not final or results[k]["eligible"]]
    if not choices:
        return study.PARENT
    return max(choices, key=lambda k: (results[k]["worst"], results[k]["mean_flight"]))


def _results(cases):
    scores = {}
    for case in cases:
        study.model(case)
        scores[case] = metrics(trials.rows(case))
    return {k: assess(row, scores[study.PARENT]) for k, row in scores.items()}


def _inputs(cases):
    return {
        k: {
            "checkpoint": archive.digest(study.path(k)),
            "blocks": [archive.digest(trials.path(k, False, j)) for j in range(len(trials.blocks(False)))],
        }
        for k in cases
    }


def needs_single(results):
    return all(min(results[k]["one_wire"].values()) < 0 for k in study.PILOTS)


def recipe_record():
    cases = (study.PARENT, *study.PILOTS)
    results = _results(cases)
    return {
        "version": 1,
        "starts": list(trials.DEVELOPMENT),
        "inputs": _inputs(cases),
        "results": results,
        "recipe": rank(results, final=False),
        "mixed_reversals": needs_single(results),
    }


def _text(data):
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _write_once(file, record):
    file.parent.mkdir(parents=True, exist_ok=True)
    text = _text(record)
    with file.open("x", encoding="utf-8") as f:
        f.write(text)
    print(file.name, archive.digest(file))


def selected_recipe(*, verify=False):
    contents = RECIPE.read_text()
    record = json.loads(contents)
    if verify and contents != _text(recipe_record()):
        raise ValueError("The pilot measurements or recipe decision changed")
    if record["recipe"] not in study.PILOTS or type(record["mixed_reversals"]) is not bool:
        raise ValueError("Unrecognized pilot recipe")
    return record["recipe"], record["mixed_reversals"]


def _receipt(revision):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Supply the full training and evaluation commit")
    selected_recipe(verify=True)
    cases = study.CASES
    results = _results(cases)
    chosen = rank(results, final=True)
    return {
        "version": 1,
        "revision": revision,
        "starts": list(trials.DEVELOPMENT),
        "inputs": _inputs(cases),
        "results": results,
        "recipe_sha256": archive.digest(RECIPE),
        "chosen": chosen,
        "path": str(study.path(chosen).relative_to(cohort.FOLDER)),
        "sha256": archive.digest(study.path(chosen)),
        "parameters": study.model(chosen).count,
        "runtime": {
            "mode": "full",
            "command_ms": 40,
            "physics_ms": 20,
            "price": 0.25,
            "weights": "frozen",
            "task_labels": False,
            "privileged_inputs": False,
            "initial_state": "fresh per visit, zero feedback, zero previous command and recurrent state",
            "elapsed_80ms_units": [1.0, 0.5],
            "readings": "always use both packets in each 80 ms interval",
            "noise": "NumPy default_rng([start, 121311]), uniform [-1,1) per motor, shared over both 40 ms commands",
            "native_feedback": "reward for the preceding 40 ms, two 20 ms physics ticks",
            "goal_feedback": "latest endpoint reward for the current or previous goal, scored on the current goal",
        },
        "starts_held_out": list(trials.REHEARSAL),
    }


def selected_file(*, verify=False):
    contents = LOCK.read_text()
    record = json.loads(contents)
    if verify and contents != _text(_receipt(record["revision"])):
        raise ValueError("Demonstration selection, timing or provenance changed")
    key = record["chosen"]
    if archive.digest(study.path(key)) != record["sha256"]:
        raise ValueError("Selected weights changed")
    return key


def freeze_recipe():
    if (
        LOCK.exists()
        or any(study.path(k).exists() for k in study.FINAL)
        or any(study.folder(recipe, i, final=True).exists() for recipe in study.PILOTS for i in study.FITS)
    ):
        raise ValueError("Decide before starting the longer continuations")
    record = recipe_record()
    _write_once(RECIPE, record)
    print("Selected recipe", record["recipe"], "mixed reversals", record["mixed_reversals"])


def _check_revision(revision):
    """Use Git only when minting the receipt. An offline reader needs no repository."""
    root = Path(__file__).resolve().parents[3]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if revision != git("rev-parse", "HEAD"):
        raise ValueError("The supplied commit does not match this checkout")
    sources = {"lab/continual", "lab/watch/experiment.py", "research/round-12/demo-design.md"}
    files = [RECIPE, *(study.path(k) for k in study.CASES)]
    files.extend(trials.path(k, False, j) for k in study.CASES for j in range(len(trials.blocks(False))))
    if git("status", "--porcelain", "--untracked-files=all", "--", *sorted(sources), *(str(p) for p in files)):
        raise ValueError("Commit the controller code, selection rules, files and development trials before freezing")
    git("ls-files", "--error-unmatch", "--", *(str(p) for p in files))


def freeze_file(revision):
    if (study.ROOT / "rehearsal").exists() or Path(__file__).with_name("blind_bodies.py").exists():
        raise ValueError("Freeze before the rehearsal or unsealing")
    _check_revision(revision)
    receipt = _receipt(revision)
    _write_once(LOCK, receipt)
    print("Selected controller", receipt["chosen"], receipt["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recipe", action="store_true")
    mode.add_argument("--freeze", metavar="COMMIT")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.recipe:
        freeze_recipe()
    elif args.freeze is not None:
        freeze_file(args.freeze)
    else:
        print("Verified", selected_file(verify=True), archive.digest(LOCK))


if __name__ == "__main__":
    main()
