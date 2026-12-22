"""Data boundaries shared by the simulator, learners and evaluation."""

import argparse
import json

from ..adaptation import model, study

CACHE = study.CACHE.with_name("r10")
FOLDER = study.FOLDER.with_name("round-10")
FITS = tuple(range(1000, 1012))
SOURCES = ("original", "fit-cross")
PILOT = 980
PAST = 16
WIDTH = 21
FIELDS = ("valid", "reward", "prior", "live", "prior_observed", "live_observed", "motion_error", "motion_size")
COLUMNS = ("valid", "prior_first", "prior_second", "live_first", "live_second")


def base_folder(init):
    if 980 <= init < 992:
        return study.CACHE / "replication"
    if init not in FITS:
        raise ValueError("Unregistered fit")
    return CACHE / "base"


def base(init, case="original"):
    path = model.path(base_folder(init), case, init)
    row = json.loads(path.with_suffix(".json").read_text())
    study.check_fit(row, init, case, path)
    return model.load(path, case), row["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the registered Round 10 source checkpoints.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    study.train(CACHE / "base", SOURCES, FITS, args.resume)
