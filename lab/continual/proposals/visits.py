"""Paired native control on fresh starts. Keep score and failures for every visit."""

import argparse
from itertools import product
from typing import ClassVar

from ..trust import archive, visits
from . import controller, fit, spec

FOLDER = spec.CACHE / "visits"
ARCHIVE = spec.DATA / "visits.json.gz"


class Protocol(visits.Protocol):
    allocation = (1020, 210000, 11009)
    gpu: ClassVar = {"rank": ("round-10", "relative-regret", "frozen")}

    def __post_init__(self):
        if self.study != "proposals" or not set(self.PRIMARY) <= set(fit.CASES):
            raise ValueError("Unregistered proposal study")

    @property
    def CASES(self):
        return {case: ("rank", 4, case, "radius-square") for case in self.PRIMARY}


P = Protocol("proposals", ",".join(fit.CASES))


def loader(p, folder, init, case):
    return controller.load(init, case)


def read():
    raw = archive.read_json(ARCHIVE)
    keys = {(case, i): fit.load(i, case)[1] for case, i in product(fit.CASES, spec.FITS)}
    return archive.check_visits(raw, P, keys)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", choices=fit.CASES, default=fit.CASES)
    p.add_argument("--inits", nargs="+", type=int, choices=spec.FITS, default=spec.FITS)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--publish", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.publish:
        doc = visits.archive(fit.CASES, p=P, folder=FOLDER, loader=loader)
        archive.save_json(ARCHIVE, doc)
    if args.check or args.publish:
        print("Verified", len(read()), "fit/method blocks")
    else:
        visits.visit(args.cases, args.inits, args.jobs, args.resume, p=P, folder=FOLDER, loader=loader)
