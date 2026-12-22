"""Check matched data, decisions committed before branching, and complete frozen visits."""

import argparse
import json
import re
from itertools import product
from pathlib import Path

import numpy as np

from .. import file_trials, latency_results
from ..attention import latency, motion, scale, scale_choice, transfer_audit
from ..decisions import audit, audit_results, confirm
from . import evaluate, model, study

P = evaluate.PROTOCOL


def _check_settings(raw, expected):
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(expected)).items()):
        raise ValueError("Unexpected protocol or cohort")


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid training fingerprint")
    return value


def fits(training, *, rebuild=False, p=P):
    """Check all four layouts, example lengths and identical updates within each seed."""
    scale_choice.costs(
        {"training": training}, [row["time"] for row in training], cases={r.architecture for r in p.recipes.values()}
    )
    files, samples = {}, {}
    for (k, i), row in zip(product(p.CASES, p.INITS), training, strict=True):
        study.check_fit(row, i, k)
        files[k, i] = _digest(row["sha256"])
        data = tuple(_digest(row[key]) for key in ("short_data", "long_data", "schedule"))
        if samples.setdefault(i, data) != data:
            raise ValueError("Unpaired examples or update order")
    if len(set(files.values())) != len(files) or len({v for sample in samples.values() for v in sample}) != 3 * len(
        samples
    ):
        raise ValueError("Duplicate training weights, examples or schedule")
    if rebuild:
        for i, (short, long, order) in samples.items():
            digests = study.prepare(i)[1]
            if digests != (short, long) or scale.prepare(i)[1][8] != short or study.plan(i)[1] != order:
                raise ValueError(f"Different regenerated training data for {i}")
    return files


def controls(raw, *, folder=None, rebuild=False, p=P):
    _check_settings(raw, p.settings())
    files = fits(raw["training"], rebuild=rebuild, p=p)
    rows = latency_results.indexed(raw, protocol=p)
    for (k, i), row in rows.items():
        if row["sha256"] != files[k, i] or tuple(row["recipe"]) != p.CASES[k]:
            raise ValueError("Visits used the wrong checkpoint or inference recipe")
    if folder is not None:
        # Regenerated timings can differ. The measurements, weights and losses must be exact.
        cache = evaluate.visits(folder, p)
        for key in ("runs", "training"):
            for a, b in zip(raw[key], cache[key], strict=True):
                recorded = a if key == "runs" else {**a, "time": b["time"]}
                if recorded != json.loads(json.dumps(b)):
                    raise ValueError(f"Different {key} in local cache")
    return rows


def renamed_predictions(net, init, sensors, motors):
    """Rename sensors, motors and the command order on one whole prefix, leaving reward and time fixed."""
    rng = np.random.default_rng([init, sensors, motors, 9081])
    steps = 18
    seen = np.tanh(rng.normal(scale=0.16, size=(steps + 1, sensors + 1)).cumsum(axis=0))
    seen[:, -1] = rng.uniform(-1, 1, size=steps + 1)
    actions = rng.uniform(-1, 1, size=(steps, motors))
    menu = rng.uniform(-1, 1, size=(21, motors))

    def reorder(n):
        order = rng.permutation(n)
        if n > 1 and np.array_equal(order, np.arange(n)):
            return np.roll(order, 1)
        return order

    wires, outputs, order = map(reorder, (sensors, motors, len(menu)))
    base = transfer_audit._restore(net, seen, actions)
    prediction = base.forecasts(seen[-1], menu, horizon=2)
    renamed = seen[:, [*wires, -1]]
    other = transfer_audit._restore(net, renamed, actions[:, outputs])
    new = other.forecasts(renamed[-1], menu[order][:, outputs], horizon=2)
    restored = new[order.argsort()]
    difference = np.max(np.abs(prediction - restored))
    if not np.isfinite(difference) or difference > 1e-8:
        raise ValueError("Renaming anonymous channels changed a reward prediction")
    original, alternative = (int(y.mean(1).argmax()) for y in (prediction, restored))
    return float(difference), int(original != alternative)


def wiring(p, folder):
    """Use actual trained files from the checked cache, including large layouts absent from training."""
    shapes = tuple(dict.fromkeys((*study.SHAPES, *latency.LAYOUTS.values())))
    errors, changes = [], 0
    for key, init in product(p.CASES, p.INITS):
        net, _ = evaluate.controller(p, folder, init, key)
        for sensors, motors in shapes:
            error, changed = renamed_predictions(net, init, sensors, motors)
            errors.append(error)
            changes += changed
    return len(errors), max(errors), changes


def _bridge(cfg, files, old):
    archive = json.loads(confirm.SOURCE.read_text())
    reference = audit_results.summarize(json.loads(audit.SOURCES["fresh"].read_text()), archive, confirm.nominated())
    drivers = {}
    for run in archive["runs"]:
        if run["case"] != "control":
            continue
        i = run["init"] + 100
        drivers[model.BASE, i] = run
        files[audit.DRIVER + "-" + model.BASE, i] = run["sha256"]
        if (
            old is not None
            and file_trials.fingerprint(motion.checkpoint(old, model.BASE, run["init"])) != run["sha256"]
        ):
            raise ValueError("Wrong Round 8 driver file")
    if cfg["seeds"] != reference[0]["seeds"]:
        raise ValueError("Wrong Round 8 starts")
    return drivers, reference


def observations(phase, raw, rows, *, folder=None, old=None, p=P):
    cfg = evaluate.settings(phase, p)
    _check_settings(raw, cfg)
    if folder is not None and evaluate.audits(phase, folder, p)["runs"] != raw["runs"]:
        raise ValueError("Archived decisions differ from cached records")
    bridge = phase == "bridge"
    files = {}
    copies = {original: key for key, original in evaluate.diagnostic_copies(p).items()}
    for (case, i), r in rows.items():
        name = evaluate.NEW_DRIVER if bridge and case == audit.DRIVER else case
        files[name + "-" + model.BASE, i] = r["sha256"]
        if name in copies:
            files[copies[name] + "-" + model.BASE, i] = r["sha256"]
    if bridge:
        drivers, reference = _bridge(cfg, files, old)
    else:
        drivers = {(model.BASE, i): rows[audit.DRIVER, i] for i in p.INITS}
    result = audit_results.measurements(raw, cfg, files, drivers)
    for original, copy in copies.items():
        values = result[1]["motion_mse"]
        a, b = (cfg["observers"].index(k) for k in (original, copy))
        if not np.array_equal(values[..., a], values[..., b]):
            raise ValueError("A diagnostic observer changed predicted motion")
    if bridge:
        for k in (*audit.COMMON, *audit.SCORES):
            a, b = reference[1][k], result[1][k]
            if k in audit.SCORES:
                a = a[..., reference[0]["observers"].index(audit.DRIVER)]
                b = b[..., cfg["observers"].index(audit.DRIVER)]
            if not np.array_equal(a, b):
                raise ValueError(f"The bridge changed the original observations for {k}")
    return result


def read(*, folder=None, old=None, rebuild=False, collect=False, p=P):
    if collect and folder is None:
        raise ValueError("Collect requires the completed measurements")
    raw = evaluate.visits(folder, p) if collect else json.loads(p.source.read_text())
    # JSON serialization also checks for nonfinite values before any publication.
    if collect:
        raw = json.loads(json.dumps(raw, allow_nan=False))
    rows = controls(raw, folder=None if collect else folder, rebuild=rebuild, p=p)
    records, summaries = {}, {}
    for phase, path in p.audits.items():
        doc = evaluate.audits(phase, folder, p) if collect else json.loads(path.read_text())
        if collect:
            doc = json.loads(json.dumps(doc, allow_nan=False))
        records[path] = doc
        summaries[phase] = observations(phase, doc, rows, folder=None if collect else folder, old=old, p=p)
    if collect:
        p.source.parent.mkdir(parents=True, exist_ok=True)
        for path, doc in {p.source: raw, **records}.items():
            scale.save_json(path, doc)
    return raw, rows, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect", action="store_true", help="Publish the checked archives from the complete local measurements"
    )
    parser.add_argument("--cache", action="store_true", help="Match every local file against the published records")
    parser.add_argument("--rebuild", action="store_true", help="Regenerate all training examples and update schedules")
    parser.add_argument(
        "--wiring", action="store_true", help="Replay live predictions under a consistent renaming of channels"
    )
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--cohort", choices=study.COHORTS, default="adaptation")
    parser.add_argument("--old", type=Path, default=evaluate.OLD)
    args = parser.parse_args()
    verify = args.collect or args.cache or args.wiring
    p = evaluate.Protocol(args.cohort, "original")
    raw, rows, observations_by_phase = read(
        folder=(args.folder or p.folder) if verify else None,
        old=args.old if verify else None,
        rebuild=args.rebuild,
        collect=args.collect,
        p=p,
    )
    print(f"Verified {len(rows)} fits and their visits with {len(observations_by_phase)} decision sets.")
    if args.wiring:
        n, error, changed = wiring(p, args.folder or p.folder)
        print(f"Checked {n} channel permutations. Largest score change {error:.3g}, changed choices {changed}.")
