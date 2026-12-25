"""Re-simulate the paired studies in an independent folder, preserving the archive."""

import argparse
import os
import re
import subprocess
import sys

import numpy as np

from . import archive, cohort


def compare(original, recomputed):
    with np.load(original, allow_pickle=False) as a, np.load(recomputed, allow_pickle=False) as b:
        if set(a) != set(b):
            raise ValueError("Changed field names")
        for key in a:
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"{original.name} {key} shape or data type changed")
            if x.dtype.kind == "f":
                np.testing.assert_allclose(x, y, rtol=0.0, atol=1.0e-8, equal_nan=False, err_msg=key)
            elif original.name == "exchange.npz" and key == "study":
                # A zip file's digest can depend on the compressor. Compare all
                # underlying arrays independently and validate both references.
                from .archive import digest

                for file, record in ((original, x), (recomputed, y)):
                    if digest(file.with_name("allocation.npz")) != str(record):
                        raise ValueError("Wrong source for timing comparison")
            else:
                np.testing.assert_array_equal(x, y, err_msg=key)


def other_data(name):
    if os.environ.get("LIVING_LOOP_REPLAY") or re.fullmatch(r"[a-zA-Z0-9_-]+", name) is None:
        raise ValueError("Use a new replay name without directory separators")
    return cohort.CACHE / "replays" / name / "data"


def check_trials(original, root, part):
    expected = archive.trials(part)
    for folder in original, root:
        found = {p.name for p in folder.glob("*.npz")}
        missing, unexpected = expected - found, found - archive.trials()
        if missing or unexpected:
            raise ValueError(f"{folder} has missing {sorted(missing)} or unexpected {sorted(unexpected)} trials")
    for name in sorted(expected):
        compare(original / name, root / name)
        print("Verified", name, flush=True)


def run(name, fits, jobs, part):
    root = other_data(name)
    if jobs < 1 or not fits or len(set(fits)) != len(fits):
        raise ValueError("Expected individual fits and a positive worker count")
    complete = tuple(fits) == cohort.FITS

    def measure(program, *flags, blocks=fits):
        command = [
            sys.executable,
            "-m",
            "lab.continual.loop." + program,
            *flags,
            "--jobs",
            str(jobs),
            "--fits",
            *map(str, blocks),
        ]
        subprocess.run(command, check=True, env={**os.environ, "LIVING_LOOP_REPLAY": name})

    if part in ("all", "control"):
        measure("replicate", "--evaluate")
    if part in ("all", "timing"):
        measure("allocation", "--evaluate", "--resume")
        measure("exchange", "--resume")
    if part in ("all", "goals"):
        from . import utility

        measure("utility", "--evaluate", "--resume", blocks=[utility.FITS[cohort.FITS.index(i)] for i in fits])
    if not complete:
        print("Saved the requested portion. Run again without --fits to assemble and verify all blocks.")
        return
    check_trials(cohort.DATA, root, part)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="independent")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--part", choices=("all", "timing", "control", "goals"), default="all")
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    a = p.parse_args()
    run(a.name, a.fits, a.jobs, a.part)
