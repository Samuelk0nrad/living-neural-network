"""Evaluate more training schedules without modifying the independent comparison."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from .. import control_results
from .. import latency_results as paired
from ..attention import scale, transfer_confirm
from . import audit, audit_results, study


def evaluate(protocol, folder, jobs, output, resume, cases, fits):
    """Compute only the additional conditions. Original fits and visits stay in the fresh archive."""
    pairs = list(product(cases, protocol.INITS))
    work = {(k, i, j): (protocol, folder, k, i, j, resume) for k, i in pairs for j in protocol.seeds(i)}
    records = transfer_confirm.execute(transfer_confirm.assess, work, jobs)
    runs = [transfer_confirm.join(protocol, k, i, [records[k, i, j] for j in protocol.seeds(i)]) for k, i in pairs]
    raw = {"numpy": np.__version__, **protocol.settings(), "training": fits, "runs": runs}
    output.parent.mkdir(exist_ok=True, parents=True)
    scale.save_json(output, raw)


def observations(phase, raw, original, protocol, records, baseline, folder=None):
    """Verify that the extra observers saw the same situations and the two common models agree exactly."""
    previous = audit_results.summarize(baseline, original, protocol.original)
    cfg = audit.settings(phase, protocol)
    if any(records.get(k) != v for k, v in json.loads(json.dumps(cfg)).items()):
        raise ValueError("Unexpected additional decision records")
    method, model = study.CASES[protocol.chosen]
    files = {(r["role"] + "-" + model, r["init"]): r["sha256"] for r in raw["training"]}
    drivers = {}
    for run in original["runs"]:
        case, i = run["case"], run["init"]
        if case == "control":
            drivers[model, i] = run
            case = "original"
        files[case + "-" + model, i] = run["sha256"]
    if folder is not None:
        for record in records["runs"]:
            path = folder / ("audit-" + phase) / f"{model}-{record['init']}-{record['body']}.json"
            if json.loads(path.read_text()) != record:
                raise ValueError("Different measurements in the additional audit cache")
    summary = audit_results.measurements(records, cfg, files, drivers)
    for k in audit.COMMON:
        np.testing.assert_array_equal(previous[1][k], summary[1][k], err_msg="Different test situations")
    for new in ("original", "candidate", "zero"):
        if new not in cfg["observers"]:
            continue
        old = method if new == "candidate" else new
        for k in audit.SCORES:
            a = previous[1][k][..., previous[0]["observers"].index(old)]
            b = summary[1][k][..., cfg["observers"].index(new)]
            np.testing.assert_array_equal(a, b, err_msg="The shared observers made different decisions")
    return summary


def compare(indexed, p, variants):
    """Apply the same whole-visit requirements to each follow-up and every control."""
    comparisons, checks = {}, {}
    for key in variants:
        scores, failures, rows = paired.compare(
            indexed, p, key, p.settings()["resampling"], extra_metrics=control_results.after_swap
        )
        comparisons[key] = rows
        checks[key] = {
            ref: paired.adoption(
                {"original": rows[ref]},
                {"original": failures[ref], key: failures[key]},
                key,
                ("tanks", "tanks_after", "wheel"),
            )
            for ref in p.PRIMARY
            if ref != key
        }
    return scores, failures, comparisons, checks


def run(description, name, protocol, folder, cases, train, training, *, report=None):
    """Use one cache for weights and visits, with separate records for each study."""
    parser = argparse.ArgumentParser(description=description)
    phases = ("gpu", "evaluate", "audit")
    parser.add_argument("phase", choices=(*phases, "report") if report else phases)
    parser.add_argument("--folder", type=Path, default=folder)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    if report:
        parser.add_argument("--check", action="store_true")
        parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.phase == "gpu":
        args.folder.mkdir(exist_ok=True, parents=True)
        train(protocol, args.folder, args.resume)
    elif args.phase == "evaluate":
        evaluate(
            protocol,
            args.folder,
            args.jobs,
            args.output or study.CACHE / f"{name}.json",
            args.resume,
            cases,
            training(protocol, args.folder),
        )
    elif args.phase == "audit":
        audit.run(
            name,
            args.jobs,
            args.folder,
            None,
            args.resume,
            False,
            args.output or study.CACHE / f"{name}-decisions.json",
            protocol,
        )
    else:
        content = report(protocol, args.verify)
        dest = study.FOLDER / f"{name}.md"
        if args.check:
            if dest.read_text() != content:
                raise SystemExit("Regenerate " + dest.name)
        else:
            dest.write_text(content)
        print(content.splitlines()[2])
