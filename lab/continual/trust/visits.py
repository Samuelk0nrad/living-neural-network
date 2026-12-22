"""Run exactly the existing 20-second tests, with each candidate driving itself."""

import argparse
import json
from functools import partial
from itertools import product
from typing import ClassVar

from .. import latency_results
from ..adaptation import deployment
from ..attention import transfer_confirm
from . import spec

BASELINES = ("original", "prior", "fit-cross", "fixed", "recent")
NOMINATED = ("switch-value", "sequence-value", "relative-regret")
FOLDER = spec.CACHE / "visits"


class Protocol(transfer_confirm.Protocol):
    def __post_init__(self):
        if self.study != "trust":
            raise ValueError("Unexpected visit protocol")

    allocation = (spec.FITS[0], 170000, 10109)
    gpu: ClassVar = {
        k: (k, "small-attention" if k == "original" else "small-attention-fit-cross", "adaptive") for k in spec.SOURCES
    }

    @property
    def PRIMARY(self):
        return tuple(self.chosen.split(","))

    @property
    def CASES(self):
        return {
            key: ("fit-cross" if key == "fit-cross" else "original", 4, key, "radius-square") for key in self.PRIMARY
        }


def protocol(cases):
    return Protocol("trust", ",".join(cases))


def controller(p, folder, init, case):
    net, digest = spec.base(init, "fit-cross" if case == "fit-cross" else "original")
    if case == "prior":
        return deployment.configure(net, "prior"), digest
    if case in ("original", "fit-cross"):
        return net, digest
    from . import scoring

    rule, fingerprint = scoring.load(init, case, digest)
    return scoring.Controller(net, rule), fingerprint


def visit(cases, inits, jobs, resume, *, p=None, folder=FOLDER, loader=controller):
    p = p or protocol(cases)
    folder.mkdir(parents=True, exist_ok=True)
    work = {(k, i, j): (p, folder, k, i, j, resume) for k, i in product(cases, inits) for j in p.seeds(i)}
    transfer_confirm.execute(partial(transfer_confirm.assess, loader=loader), work, jobs)


def archive(cases, *, p=None, folder=FOLDER, loader=controller):
    p = p or protocol(cases)
    runs = []
    for case, init in product(cases, p.INITS):
        chunks = [json.loads((folder / f"{case}-{init}-{seed}.json").read_text()) for seed in p.seeds(init)]
        row = transfer_confirm.join(p, case, init, chunks)
        if row["sha256"] != loader(p, folder, init, case)[1]:
            raise ValueError("Visit record does not match model")
        runs.append(row)
    data = {**p.settings(), "runs": runs}
    latency_results.indexed(data, protocol=p)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--inits", nargs="+", type=int, default=spec.FITS, choices=spec.FITS)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    visit(args.cases, args.inits, args.jobs, args.resume)
