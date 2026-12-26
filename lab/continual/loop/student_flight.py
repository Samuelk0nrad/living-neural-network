"""Frozen student checkpoints on the public fixed-target quad.

Supply --weight once per file to create a new panel. Omit weights to read
offline, or supply them with --verify to check bytes or --replay to fly again.
"""

import argparse
import gzip
import io
import json
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import fmean

from lab.continual.loop import flight_transfer as flight
from lab.continual.loop.flight_transfer import (
    BATCH,
    DELAYS,
    SEEDS,
    SENSORS,
    _json,
    _require,
    _sha,
)

FIELDS = ("clear_5s", "clear", "sustained_5s", "sustained", "stable_s", "reward")


def _batch(task):
    from lab.continual.loop import hover_check as hover
    from lab.continual.loop import motor_diversity, policy

    raw, sensors, delay, seeds = task
    _require(hover.quad.DT == 1 / flight.HZ and hover.quad.REACH_DISTANCE == 0.4, "physics")
    net, _ = policy.load(io.BytesIO(raw))
    bodies = [motor_diversity._Launch(seed, sensors) for seed in seeds]
    cables = [flight._cable(b) for b in bodies]
    hover._run(net, bodies, seeds, delay, flight.TICKS // 2)
    return cables, [flight._measure(b, s, delay) for b, s in zip(bodies, seeds, strict=True)]


def _protocol(ids):
    return dict(flight._protocol(), study="student-flight", sha256=ids)


def _headers(ids):
    for name, sensors, delay in product(sorted(ids), SENSORS, DELAYS):
        yield {"name": name, "sha256": ids[name], "sensors": sensors, "delay_ms": delay}


def _label(name):
    return isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name)


def _validate(doc, expected=None):
    _require(
        isinstance(doc, dict) and doc.keys() == {"protocol", "cables", "trials"},
        "inventory",
    )
    p = doc["protocol"]
    ids = p.get("sha256") if isinstance(p, dict) else None
    _require(isinstance(ids, dict) and ids and _json(p) == _json(_protocol(ids)), "protocol")
    for name, digest in ids.items():
        _require(
            _label(name) and isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
            "identity",
        )
    _require(expected is None or ids == expected, "checkpoint identity")
    _require(_sha(_json(doc["cables"])) == flight.CABLE_SHA, "sensor or motor cable")
    trials = doc["trials"]
    _require(isinstance(trials, list), "trials")
    for trial, header in zip(trials, _headers(ids), strict=True):
        _require(isinstance(trial, dict) and isinstance(trial.get("rows"), list), "trial")
        _require(
            _json({k: v for k, v in trial.items() if k != "rows"}) == _json(header),
            "trial identity",
        )
        for seed, row in zip(SEEDS, trial["rows"], strict=True):
            flight._check_row(row, seed, header["delay_ms"])
    return doc


def _digests(weights):
    return {name: _sha(raw) for name, raw in weights.items()}


def _collect(weights, jobs):
    ids = _digests(weights)
    trials = [dict(header, rows=[]) for header in _headers(ids)]
    chunks = [SEEDS[i : i + BATCH] for i in range(0, len(SEEDS), BATCH)]
    tasks = [(weights[t["name"]], t["sensors"], t["delay_ms"], seeds) for t, seeds in product(trials, chunks)]
    cables = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for (t, seeds), (maps, rows) in zip(product(trials, chunks), pool.map(_batch, tasks), strict=True):
            for seed, cable, row in zip(seeds, maps, rows, strict=True):
                full = cables.setdefault(seed, cable)
                keep = [k for k in full["inputs"] if abs(k) <= t["sensors"]]
                _require(cable == dict(full, inputs=keep), "unpaired wiring")
                t["rows"].append(row)
    return _validate(
        {"protocol": _protocol(ids), "cables": list(cables.values()), "trials": trials},
        ids,
    )


def validate(path, weights=None):
    """Check the portable panel offline. Optionally compare label-to-file hashes."""
    data = Path(path).read_bytes()
    try:
        raw = gzip.decompress(data)
        archive = json.loads(raw)
    except (OSError, EOFError, zlib.error, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid student flight archive") from exc
    _require(isinstance(archive, dict) and archive.keys() == {"panel", "sha256"}, "archive")
    doc = archive["panel"]
    _require(_json(archive) == raw and _sha(_json(doc)) == archive["sha256"], "checksum")
    return _validate(doc, None if weights is None else _digests(weights))


def write(path, weights, jobs=1):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    doc = _collect(weights, jobs)
    payload = _json({"panel": doc, "sha256": _sha(_json(doc))})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(gzip.compress(payload, mtime=0))
    return validate(path, weights)


def replay(path, weights, jobs=1):
    doc = validate(path, weights)
    _require(_json(_collect(weights, jobs)) == _json(doc), "replay mismatch")
    return doc


def _index(doc):
    return {(t["name"], t["sensors"], t["delay_ms"]): t["rows"] for t in doc["trials"]}


def _cells(trials, groups, starts):
    for name, names in groups.items():
        for n in SENSORS:
            for d in (*DELAYS, "both"):
                rows = [r for k in names for ms in (DELAYS if d == "both" else (d,)) for r in trials[k, n, ms]]
                for signs, seeds in {"all": SEEDS, **starts}.items():
                    stats = flight._metrics([r for r in rows if r["seed"] in seeds])
                    metrics = {k: stats[k] for k in ("visits", *FIELDS, "held_s")}
                    yield dict(name=name, sensors=n, delay_ms=d, wiring=signs, **metrics)


def summary(doc, controls=None):
    starts = {"mixed": [], "uniform": []}
    for seed, cable in zip(SEEDS, doc["cables"], strict=True):
        signs = {v > 0 for v in cable["motors"]}
        starts["uniform" if len(signs) == 1 else "mixed"].append(seed)
    ids = doc["protocol"]["sha256"]
    students = {name: (name,) for name in sorted(ids)}
    trials = _index(doc)
    out = {
        "sha256": _sha(_json(doc)),
        "weights": ids,
        "starts": starts,
        "cells": list(_cells(trials, students, starts)),
    }
    if controls is not None:
        path = Path(controls)
        if not path.is_dir():
            _require(path.name == flight.FILE, "control archive filename")
            path = path.parent
        ref = flight.validate(path)
        _require(ref["cables"] == doc["cables"], "control wiring")
        groups = {
            "original": flight.ORIGINAL,
            **{n: (n,) for n in (flight.DEMO, *flight.CONTROLS)},
        }
        out["controls_sha256"] = _sha(_json(ref))
        original = _index(ref)
        out["controls"] = list(_cells(original, groups, starts))
        out["paired"] = []
        # Average control fits within each matched start and delay before averaging differences.
        for name, n, group in product(students, SENSORS, groups):
            pairs = []
            for delay in DELAYS:
                fits = [original[k, n, delay] for k in groups[group]]
                pairs.extend(zip(trials[name, n, delay], *fits, strict=True))
            gain = {k: fmean(r[k] - fmean(c[k] for c in cs) for r, *cs in pairs) for k in FIELDS}
            out["paired"].append(dict(name=name, sensors=n, control=group, **gain))
    return out


def results(data):
    from lab.continual.loop.tables import table

    starts = data["starts"]
    report = [
        (
            f"Only {len(starts['uniform'])} of {len(SEEDS)} starts have uniform motor signs. "
            f"The other {len(starts['mixed'])} are mixed. Both delays reuse the same starts."
        ),
        (
            "Clear counts contact-free flights through 5 or 20 s. Hold requires continuous stability after 1 s. "
            "Mean stable time counts the first flight from launch. Held time skips 1 s. Mean reward includes relaunches."
        ),
    ]
    for key in ("cells", "controls"):
        if key not in data:
            continue
        if key == "controls":
            report.append("Original pools eight fits. The demo and both controls are separate.")
        report.append(
            table(
                ("Student" if key == "cells" else "Control")
                + "|Sensors|Delay ms|Signs|Visits|Clear 5 / 20|Hold 5 / 20|Stable s|Held s|Reward",
                [
                    (
                        r["name"],
                        r["sensors"],
                        r["delay_ms"],
                        r["wiring"],
                        r["visits"],
                        f"{r['clear_5s']} / {r['clear']}",
                        f"{r['sustained_5s']} / {r['sustained']}",
                        f"{r['stable_s']:.3f}",
                        f"{r['held_s']:.3f}",
                        f"{r['reward']:.4f}",
                    )
                    for r in data[key]
                ],
            )
        )
    if "paired" in data:
        report.append("Student minus control on matched starts and delays. Event differences are fractions.")
        report.append(
            table(
                "Student|Sensors|Control|Clear 5|Clear 20|Hold 5|Hold 20|Stable s|Reward",
                [
                    (
                        r["name"],
                        r["sensors"],
                        r["control"],
                        *(f"{r[k]:+.4f}" for k in FIELDS),
                    )
                    for r in data["paired"]
                ],
            )
        )
    report.append(f"Panel SHA-256 {data['sha256']}")
    return "\n\n".join(report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weight", action="append", default=[], metavar="LABEL=FILE.npz")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--controls",
        type=Path,
        help="Original flight-transfer directory or visits.json.gz",
    )
    parser.add_argument("--json", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if (args.replay or args.verify) and not args.weight:
        parser.error("Supply all original --weight files")
    paths = {}
    for pair in args.weight:
        name, _, file = pair.partition("=")
        if not _label(name) or not file or name in paths:
            parser.error("Expected distinct public LABEL=FILE entries without paths in labels")
        paths[name] = Path(file)
    weights = {name: path.read_bytes() for name, path in paths.items()}
    if not weights or args.verify:
        doc = validate(args.out, weights or None)
    elif args.replay:
        doc = replay(args.out, weights, args.jobs)
    else:
        doc = write(args.out, weights, args.jobs)
    data = summary(doc, args.controls)
    print(json.dumps(data, allow_nan=False, indent=2) if args.json else results(data))


if __name__ == "__main__":
    main()
