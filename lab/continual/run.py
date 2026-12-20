"""Small deterministic experiment runner shared by the three tracks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def run(args, jobs, worker, *, flatten=False, **settings):
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    results = [None] * len(jobs)
    if args.jobs == 1:
        for i, job in enumerate(jobs):
            results[i] = worker(*job)
            print(f"{i + 1}/{len(jobs)} {job}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(len(jobs), args.jobs)) as pool:
            futures = {pool.submit(worker, *job): i for i, job in enumerate(jobs)}
            for completed, future in enumerate(as_completed(futures), 1):
                i = futures[future]
                results[i] = future.result()
                print(f"{completed}/{len(jobs)} {jobs[i]}", flush=True)
    if flatten:
        results = [record for batch in results for record in batch]
    payload = {"numpy": np.__version__, **settings, "runs": results}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(".json.part")
    temporary.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(args.output)
