"""Run independent copies of one lifetime treatment together on one training GPU.

The regular single-fit runner remains the reference. Each copy owns its weights,
optimizer, clipping statistics, training tapes and portable checkpoints.
"""

import argparse
from dataclasses import replace

import torch

from . import independent, lifetime, train


def _batches(members):
    from .lifetime_group import GroupBatch

    sizes = members[0].recipe.batches()
    models = [m.net for m in members]
    # One layout is executed at a time, and all persistent buffers (including
    # gradient storage) live outside the shared temporary workspace.
    pool = torch.cuda.graph_pool_handle()
    stream = torch.cuda.Stream()
    batches = {}
    for layout in dict.fromkeys(sizes):
        s, a, variety = layout
        jobs = [(replace(m.recipe, sensors=s, motors=a, variety=variety), m.case) for m in members]
        batches[layout] = GroupBatch(models, jobs, pool=pool, stream=stream)
    return lambda j: batches[sizes[j % len(sizes)]](j)


def together(members, *, stop=lifetime.UPDATES, report=lifetime.REPORT):
    if any(m.physical for m in members):
        raise ValueError("Expected only lifetime fits")
    independent.train_group(members, _batches, stop=stop, report=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True, choices=lifetime.ALL_TRAIN)
    parser.add_argument("--fits", nargs="+", type=int, required=True, choices=lifetime.FITS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("A treatment was repeated")
    torch.set_num_threads(1)
    for case in args.cases:
        independent.fit(case, args.fits, together, physical=False, resume=args.resume)
        train.release_graphs()


if __name__ == "__main__":
    main()
