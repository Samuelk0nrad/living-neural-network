"""Run a recorded Round 11 controller on a CPU without a training cache or a server."""

import argparse
import json
from functools import partial

import numpy as np

from .. import control_selection, latency_check, motion_check
from . import budget, controller, fit, followup, native, spec, visits

STUDIES = {"primary": None, "budget": budget.STUDY, "followup": followup.STUDY}


def verify(study, init, case, name, condition, seed=None, *, records=None):
    if study not in STUDIES or init not in spec.FITS or name not in spec.BODIES:
        raise ValueError("Choose a recorded study, fit and body")
    protocol = STUDIES[study]
    starts = list((protocol or visits.P).seeds(init))
    if seed is None:
        seed = starts[0]
    if seed not in starts or condition not in (("trials", "delayed") if protocol else visits.P.DELAYS):
        raise ValueError("Choose an archived start and timing")
    if protocol:
        if case not in protocol.cases:
            raise ValueError("Choose a method in this comparison")
        data = protocol.read() if records is None else records
        delay = 0 if condition == "trials" else 40
        row = data[
            protocol.cases.index(case),
            spec.FITS.index(init),
            starts.index(seed),
            spec.BODIES.index(name),
            native.DELAYS.index(delay),
        ]
        net, _ = protocol.load(init, case)
        x = native.drive(net, name, delay, seed, details=protocol.details)
        if not np.array_equal(x, row):
            raise ValueError("Different intervention visit")
        fields = followup.FIELDS if protocol.details else native.FIELDS
        return dict(zip(fields, x, strict=True))
    if case not in fit.CASES:
        raise ValueError("Choose a primary visit or one of its controls")
    data = visits.read() if records is None else records
    net, digest = controller.load(init, case)
    source = data[case, init]
    if source["sha256"] != digest:
        raise ValueError("Different generator or decision rule")
    (expected,) = [r for r in source[condition] if (r["seed"], r["body"]) == (seed, name)]
    actual = latency_check.rollout(
        net,
        motion_check.body(name, seed),
        name,
        seed,
        condition,
        4,
        transform=partial(control_selection.transform, mode="radius-square"),
    )
    if expected != actual:
        raise ValueError("Different native visit")
    return actual


def sample():
    count = 0
    for study, protocol in STUDIES.items():
        data = protocol.read() if protocol else visits.read()
        cases = protocol.cases if protocol else fit.CASES
        timings = ("trials", "delayed") if protocol else tuple(visits.P.DELAYS)
        for j, case in enumerate(cases):
            init = spec.FITS[count % len(spec.FITS)]
            body = spec.BODIES[count % len(spec.BODIES)]
            condition = timings[j % len(timings)]
            seed = list((protocol or visits.P).seeds(init))[count % 8]
            verify(study, init, case, body, condition, seed, records=data)
            print("Matched", study, case, init, body, condition, seed, flush=True)
            count += 1
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", choices=STUDIES, default="primary")
    p.add_argument("--case", default="refine-slope")
    p.add_argument("--init", type=int, choices=spec.FITS, default=1020)
    p.add_argument("--seed", type=int)
    p.add_argument("--body", choices=spec.BODIES, default="arm")
    p.add_argument("--condition", choices=visits.P.DELAYS, default="delayed")
    p.add_argument("--sample", action="store_true")
    args = p.parse_args()
    if args.sample:
        print("Matched", sample(), "full visits")
    else:
        print(json.dumps(verify(args.study, args.init, args.case, args.body, args.condition, args.seed), indent=2))
