"""Finish the three predeclared studies in dependency order, one training block at a time."""

import argparse

from . import archive, cohort, post, pretraining


def train(init):
    print("Training paired block", init, flush=True)
    # End-of-stage files need to be verified before a descendant can inherit them.
    pretraining.fit(init, True)
    pretraining.export(init)
    for name in cohort.STEPS:
        cohort.train(name, init, resume=True)
        archive.export([name], [init])
    for case in post.CASES:
        post.fit(case, init, True)
    print("Completed paired block", init, flush=True)


def evaluate(fits, jobs):
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product

    from . import assess, guards, qualify, retention

    for kind in archive.CASES:
        qualify.run(kind, fits, jobs, True)
    post.collect(post.KINDS, fits, jobs, True)
    for study, cases in guards.CASES.items():
        guards.collect(study, cases, fits, jobs, True)
    with ProcessPoolExecutor(min(jobs, 3)) as pool:
        list(pool.map(retention.measure, product(retention.CASES, fits, (True,))))
    all_fits = tuple(fits) == cohort.FITS
    if all_fits:
        for kind in archive.CASES:
            qualify.assemble(kind)
        post.assemble()
        for study in guards.CASES:
            guards.assemble(study)
        retention.assemble()
        pretraining.collect(jobs)
    for study in assess.STUDIES:
        assess.collect(fits, jobs, resume=True, study=study)
        if all_fits:
            assess.read(study=study)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true")
    action.add_argument("--evaluate", action="store_true")
    p.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    if len(set(args.fits)) != len(args.fits) or args.jobs < 1:
        p.error("Use unique training seeds and positive worker count")
    if args.train:
        for init in args.fits:
            train(init)
    if args.evaluate:
        evaluate(args.fits, args.jobs)
