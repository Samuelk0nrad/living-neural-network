"""Carry the cached reference runs over to a new stamp, for a change that touches no existing life.

The bench keeps the reference runs of every life (expert, random, still) in lab/.cache,
keyed by a stamp over lab/worlds/*.py and lab/life.py. Any change there makes a new stamp
and every reference is computed again (about 10 minutes on 12 processes, and until then
every bench run computes its own). When a change only ADDS something (a new world file,
a line in lab/worlds/__init__.py), the old references are still exact, and this script
copies them to the names the new stamp asks for:

    PYTHONPATH=. uv run python research/tools/rekey.py <old stamp> <new stamp>

    old stamp: `_source_stamp()` of lab.bench before the change (the lead notes it in research/TREE.md)
    new stamp: the same after the change

It tries every life of the present suite with seeds 0 to 11 at the usual scales, and
leaves alone what is not there. Only for changes that leave the existing worlds and
lab/life.py byte for byte as they were: check that with `git diff` or `cmp`, and check
a few copied references against fresh ones.
"""

import hashlib
import shutil
import sys

from lab.bench import CACHE
from lab.suite import LIVES

SCALES = (1.0, 0.75, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.02, 0.01)


def name(stamp: str, life_name: str, seed: int, scale: float) -> str:
    life = LIVES[life_name].scaled(scale)
    key = hashlib.sha1(f"{stamp}/{life!r}/{seed}".encode()).hexdigest()[:16]
    return f"{life_name}-{seed}-{key}.json"


if __name__ == "__main__":
    old, new = sys.argv[1:3]
    copied = there = 0
    for life_name in LIVES:
        for scale in SCALES:
            for seed in range(12):
                source = CACHE / name(old, life_name, seed, scale)
                target = CACHE / name(new, life_name, seed, scale)
                if not source.exists():
                    continue
                if target.exists():
                    there += 1
                    continue
                shutil.copyfile(source, target)
                copied += 1
    print(f"{copied} references copied from stamp {old} to {new}; {there} were there already")
