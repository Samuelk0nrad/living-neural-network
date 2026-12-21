"""Audit the eleven frozen motion models on the same command menus as the reward estimators."""

import json

from .. import file_trials
from ..run import arguments, run
from . import command_study as study
from . import motion, motion_choice, trust

SOURCE = trust.FOLDER / "data/motion-command.json"
FIELDS = ("case", "init", "sha256", "parameters", "updates")


def measure(case, init, reference):
    """Load an already measured checkpoint, independently verifying the training identity."""
    path = motion.checkpoint(motion.OUTPUT, case, init)
    if reference["sha256"] != file_trials.fingerprint(path):
        raise ValueError("Motion checkpoint changed")
    net = motion.load(path, case)
    if (
        (reference["case"], reference["init"]) != (case, init)
        or reference["updates"] != motion.UPDATES
        or reference["parameters"] != sum(w.size for w in net.weights)
    ):
        raise ValueError("Incorrect motion identity")
    identity = {k: reference[k] for k in FIELDS}
    return {**identity, **study.collect(net, init)}


def jobs():
    saved = json.loads(motion.SOURCE.read_text())
    motion_choice.validate(saved)
    return [(r["case"], r["init"], {k: r[k] for k in FIELDS}) for r in saved["runs"]]


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, jobs(), measure, **study.settings(motion.CASES))
