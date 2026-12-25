"""Train full-batch physical continuations concurrently with independent optimizers."""

import argparse

import torch

from . import coverage, independent, train
from .paired_batches import HALVES

SUPPORTED = tuple(k for k in coverage.GPU if k not in HALVES)


def together(members, *, stop, report=coverage.REPORT, device="cuda", graph=True):
    from .coverage_group import GroupWindows

    # The demo has its own schedule and output inventory. Keep it out of
    # the standard coverage CLI, which derives layouts from coverage.schedule.
    if any(not m.physical or m.case not in (*SUPPORTED, *coverage.PILOT) for m in members):
        raise ValueError("Group only complete physical batches on the registered schedules")

    def batch(group):
        return GroupWindows(
            [m.net for m in group],
            [m.recipe for m in group],
            coverage.setting(group[0].case),
            parents=[m.parent for m in group],
            graph=graph,
        )

    independent.train_group(members, batch, stop=stop, report=report, device=device, graph=graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True, choices=SUPPORTED)
    parser.add_argument("--fits", nargs="+", type=int, required=True, choices=coverage.FITS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--verify", action="store_true", help="Compare serial and grouped training in temporary folders")
    parser.add_argument("--existing", action="store_true", help="Use the first saved serial checkpoints as references")
    args = parser.parse_args()
    if args.existing and not args.verify:
        parser.error("--existing requires --verify")
    if len(args.fits) < 2 or any(len(set(g)) != len(g) for g in (args.cases, args.fits)):
        parser.error("Use distinct cases and at least two distinct fits")
    torch.set_num_threads(1)
    if not torch.set_flush_denormal(True):
        raise RuntimeError("Physical practice requires denormal flushing")
    for case in args.cases:
        if args.verify:
            independent.verify(case, args.fits, together, physical=True, existing=args.existing)
        else:
            independent.fit(case, args.fits, together, physical=True, resume=args.resume)
        train.release_graphs()


if __name__ == "__main__":
    main()
