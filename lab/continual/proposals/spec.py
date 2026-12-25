"""Round 11 data allocation and fixed model choices."""

from functools import lru_cache

from ..trust import choices, portable
from ..trust import spec as trust

ROOT = trust.FOLDER.with_name("round-11")
CACHE = trust.CACHE.with_name("r11")
DATA = ROOT / "data"
FITS = tuple(range(1020, 1032))
PILOTS = tuple(range(1000, 1012))
MAIN = choices.MAIN
EXTRA = choices.EXTRA
BODIES = MAIN + EXTRA


@lru_cache(maxsize=32)
def rank(init):
    if init not in FITS + PILOTS:
        raise ValueError("Unknown frozen network")
    return portable.load(init, "rank" if init in FITS else "relative-regret")
