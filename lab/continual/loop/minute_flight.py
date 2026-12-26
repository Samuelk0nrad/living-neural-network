"""One-minute fixed-target public quad. Supply --weight to run or resume.

Without weights, read OUT/visits.json.gz or a standalone copy of that file.
Reporting and validation require only the standard library.
"""

import argparse
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import re
import zlib
from itertools import product
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

SEEDS = tuple(range(3187000, 3187064))
SENSORS, DELAYS, WINDOWS = (38, 12), (0, 40), (5, 20, 60)
HZ, TICKS = 50, 3000
FILE = "visits.json.gz"
CABLE_SHA = "3c81acf1bf91cc5bffa05c5a528a80338cd70a978cc7d267d0ee686cb79dc544"
PROTOCOL = {
    "study": "minute-flight",
    "version": 1,
    "seeds": list(SEEDS),
    "sensors": list(SENSORS),
    "delays_ms": list(DELAYS),
    "windows_s": list(WINDOWS),
    "hz": HZ,
    "command_ms": 40,
    "batch": 1,
    "target": "launch",
    "control": "ordinary",
    "cable_sha256": CABLE_SHA,
    "skip_ticks": HZ,
}
SOURCES = {
    "minute_flight",
    "api",
    "life",
    "base",
    "quad",
    "wired",
    "config",
    "policy",
    "rhythm",
    "hover_check",
    "motor_diversity",
    "flight_transfer",
}


def _require(test, label):
    if not test:
        raise ValueError(f"Invalid minute flight {label}")


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _digest(obj):
    return _sha(_json(obj))


def _label(name):
    return isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name)


def _ids(weights):
    return {name: _sha(raw) for name, raw in weights.items()}


def _lineage():
    import numpy as np

    from lab import api, life
    from lab.continual import wired
    from lab.continual.loop import (
        config,
        flight_transfer,
        hover_check,
        motor_diversity,
        policy,
        rhythm,
    )
    from lab.worlds import base, quad

    modules = (api, life, base, quad, wired, config, policy, rhythm, hover_check, motor_diversity, flight_transfer)
    code = {m.__name__.split(".")[-1]: _sha(Path(m.__file__).read_bytes()) for m in modules}
    code["minute_flight"] = _sha(Path(__file__).read_bytes())
    return {"sources": code, "numpy": np.__version__}


def _cables():
    from lab.continual.loop import flight_transfer as flight
    from lab.continual.loop import motor_diversity

    return [flight._cable(motor_diversity._Launch(seed, 38)) for seed in SEEDS]


def _manifest(doc, expected=None):
    _require(isinstance(doc, dict) and doc.keys() == {"protocol", "weights", "sources", "numpy", "cables"}, "manifest")
    _require(_json(doc["protocol"]) == _json(PROTOCOL), "protocol")
    _require(_digest(doc["cables"]) == CABLE_SHA, "wiring")
    ids, sources = doc["weights"], doc["sources"]
    _require(isinstance(ids, dict) and ids and all(map(_label, ids)), "checkpoint names")
    _require(isinstance(sources, dict) and sources.keys() == SOURCES, "source inventory")
    for value in (*ids.values(), *sources.values()):
        _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "digest")
    _require(isinstance(doc["numpy"], str) and re.fullmatch(r"[0-9][a-zA-Z0-9.+_-]*", doc["numpy"]), "NumPy")
    _require(expected is None or ids == expected, "checkpoint identity")
    return doc


def _keys(manifest):
    for seed, sensors, delay, name in product(SEEDS, SENSORS, DELAYS, sorted(manifest["weights"])):
        cable = manifest["cables"][seed - SEEDS[0]]
        reduced = dict(cable, inputs=[k for k in cable["inputs"] if abs(k) <= sensors])
        yield {
            "name": name,
            "seed": seed,
            "sensors": sensors,
            "delay_ms": delay,
            "sha256": manifest["weights"][name],
            "cable_sha256": _digest(reduced),
        }


def _metrics(row):
    """Decode a high-bit-first mask of strictly pre-contact, post-step samples."""
    n = row["before"]
    mask = row["stable_bits"]
    _require(isinstance(mask, str) and len(mask) == 2 * ((n + 7) // 8) and re.fullmatch("[0-9a-f]*", mask), "mask")
    bits = "".join(f"{byte:08b}" for byte in bytes.fromhex(mask))
    _require("1" not in bits[n:], "mask padding")
    bits = bits[:n]
    values = {}
    for seconds in WINDOWS:
        end = seconds * HZ
        held = bits[HZ:end].count("1")
        values.update(
            {
                f"clear_{seconds}s": n >= end,
                f"sustained_{seconds}s": held == end - HZ,
                f"stable_{seconds}s": bits[:end].count("1") / HZ,
                f"held_{seconds}s": held / HZ,
            }
        )
    # The first eligible loss is the transition from stable to unstable
    # at or after tick 51. A late initial acquisition alone is not recovery.
    edge = bits.find("10", HZ - 1)
    loss = edge + 1
    back = bits.find("1", loss) if edge >= 0 else -1
    values["deviation_s"] = (loss + 1) / HZ if edge >= 0 else None
    values["recovery_s"] = (back - loss) / HZ if back >= 0 else None
    values["first_s"] = min(n + 1, TICKS) / HZ
    return values


def _measure(body):
    import numpy as np

    from lab.continual.loop import hover_check as hover

    rewards = np.asarray(body.rewards)
    _require(not body._wiring.faults and rewards.shape == (TICKS // 2,) and np.isfinite(rewards).all(), "visit")
    data = np.asarray(body.before, dtype=float).reshape(-1, 7)
    n = len(data)
    _require(n <= TICKS and np.isfinite(data).all(), "trajectory")
    offset = data[:, :3] - hover.quad.LAUNCH
    distance = np.linalg.norm(offset, axis=1)
    speed = np.linalg.norm(data[:, 3:6], axis=1)
    tilt = np.degrees(np.arccos(np.clip(data[:, 6], -1, 1)))
    stable = (distance < 0.4) & (abs(offset[:, 2]) <= 0.2) & (speed <= 0.5) & (tilt <= 15)
    peak = int(distance.argmax()) if n else None
    row = {
        "before": n,
        "crashes": body.crashes,
        "stable_bits": np.packbits(stable).tobytes().hex(),
        "peak_m": float(distance[peak]) if n else None,
        "peak_tick": peak + 1 if n else None,
        "reward": float(rewards.mean()),
    }
    metrics = _metrics(row)
    for seconds in WINDOWS:
        ticks = seconds * HZ
        native = hover._physical(body.before[:ticks], ticks)
        _require(
            metrics[f"clear_{seconds}s"] == native["clear"]
            and metrics[f"sustained_{seconds}s"] == native["sustained"]
            and metrics[f"stable_{seconds}s"] == native["stable_s"]
            and round(metrics[f"held_{seconds}s"] * HZ) == round(native["score"] * (ticks - HZ)),
            "native hover agreement",
        )
    return row


def _fly(raw, key):
    from lab.continual.loop import flight_transfer as flight
    from lab.continual.loop import hover_check as hover
    from lab.continual.loop import motor_diversity, policy

    _require(
        hover.HZ == HZ and hover.quad.DT == 1 / HZ and hover.quad.REACH_DISTANCE == 0.4 and hover.quad.DOWN_TICKS == HZ,
        "physics",
    )
    _require(_sha(raw) == key["sha256"], "checkpoint identity")
    net, _ = policy.load(io.BytesIO(raw))
    body = motor_diversity._Launch(key["seed"], key["sensors"])
    _require(_digest(flight._cable(body)) == key["cable_sha256"], "unpaired wiring")
    hover._run(net, [body], (key["seed"],), key["delay_ms"], TICKS // 2)
    return _measure(body)


def _check(row, key):
    fields = {"before", "crashes", "stable_bits", "peak_m", "peak_tick", "reward"}
    _require(isinstance(row, dict) and row.keys() == key.keys() | fields, "fields")
    _require(_json({k: row[k] for k in key}) == _json(key), "visit identity")
    n, crashes, reward = row["before"], row["crashes"], row["reward"]
    _require(type(n) is int and 0 <= n <= TICKS, "pre-contact ticks")
    _require(type(crashes) is int and int(n < TICKS) <= crashes <= (TICKS - n + HZ) // (HZ + 1), "contacts")
    _require(type(reward) is float and -1 <= reward <= 1, "reward")
    metrics = _metrics(row)
    peak, tick = row["peak_m"], row["peak_tick"]
    if n:
        _require(type(tick) is int and 1 <= tick <= n and type(peak) is float and 0 <= peak <= 7.5, "peak")
        if peak >= 0.4:
            mask = bytes.fromhex(row["stable_bits"])
            _require(not mask[(tick - 1) // 8] & (128 >> ((tick - 1) % 8)), "peak stability")
    else:
        _require(peak is None and tick is None, "empty trajectory")
    return metrics


def _save(path, obj):
    """Publish a complete file in one operation. Abandoned temporary files are ignored."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = gzip.compress(_json({"data": obj, "sha256": _digest(obj)}), mtime=0)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    try:
        os.link(tmp.name, path)
    except FileExistsError:
        _require(_json(_read(path)) == _json(obj), "conflicting output")
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _read(path):
    try:
        raw = gzip.decompress(path.read_bytes())
        archive = json.loads(raw)
    except (OSError, EOFError, zlib.error, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid minute flight archive {path.name}") from exc
    _require(isinstance(archive, dict) and archive.keys() == {"data", "sha256"}, "envelope")
    _require(_json(archive) == raw and _digest(archive["data"]) == archive["sha256"], "checksum")
    return archive["data"]


def _shard_path(out, key):
    return out / "shards" / key["name"] / f"{key['seed']}-{key['sensors']}-{key['delay_ms']}.json.gz"


def _shard(path, lineage, key):
    data = _read(path)
    _require(
        isinstance(data, dict) and data.keys() == {"manifest_sha256", "row"} and data["manifest_sha256"] == lineage,
        "shard lineage",
    )
    _check(data["row"], key)
    return data["row"]


def _task(args):
    path, lineage, key, raw = args
    row = {**key, **_fly(raw, key)}
    _check(row, key)
    _save(path, {"manifest_sha256": lineage, "row": row})


def _validate(doc, expected=None):
    _require(isinstance(doc, dict) and doc.keys() == {"manifest", "rows"} and isinstance(doc["rows"], list), "panel")
    manifest = _manifest(doc["manifest"], expected)
    for row, key in zip(doc["rows"], _keys(manifest), strict=True):
        _check(row, key)
    return doc


def validate(path, weights=None):
    """Validate a complete archive offline, optionally comparing frozen checkpoint bytes."""
    path = Path(path)
    return _validate(_read(path / FILE if path.is_dir() else path), None if weights is None else _ids(weights))


def write(out, weights, jobs=1):
    """Resume a fixed panel, scheduling only missing visits. A changed input fails closed."""
    out = Path(out)
    _require(type(jobs) is int and jobs > 0, "job count")
    ids = _ids(weights)
    mpath = out / "manifest.json.gz"
    if (out / FILE).exists():
        return validate(out, weights)
    lineage = _lineage()
    if not mpath.exists():
        manifest = _manifest(dict(protocol=PROTOCOL, weights=ids, cables=_cables(), **lineage), ids)
        _save(mpath, manifest)
    manifest = _manifest(_read(mpath), ids)
    _require(all(manifest[k] == v for k, v in lineage.items()), "source or NumPy change")
    digest = _digest(manifest)
    tasks = []
    for key in _keys(manifest):
        path = _shard_path(out, key)
        if path.exists():
            _shard(path, digest, key)
        else:
            tasks.append((path, digest, key, weights[key["name"]]))
    if jobs == 1:
        for task in tasks:
            _task(task)
    elif tasks:
        with multiprocessing.Pool(min(jobs, len(tasks))) as pool:
            for _ in pool.imap_unordered(_task, tasks, chunksize=1):
                pass
    rows = [_shard(_shard_path(out, key), digest, key) for key in _keys(manifest)]
    doc = _validate({"manifest": manifest, "rows": rows}, ids)
    _save(out / FILE, doc)
    return validate(out, weights)


def _cell(name, sensors, delay, rows):
    decoded = [_metrics(row) for row in rows]
    cell = {"name": name, "sensors": sensors, "delay_ms": delay, "visits": len(rows)}
    for seconds in WINDOWS:
        for kind in ("clear", "sustained", "stable", "held"):
            key = f"{kind}_{seconds}s"
            reduction = sum if kind in ("clear", "sustained") else fmean
            cell[key] = reduction(r[key] for r in decoded)
    recovered = [r["recovery_s"] for r in decoded if r["recovery_s"] is not None]
    worst = max((r for r in rows if r["peak_m"] is not None), key=lambda r: r["peak_m"], default=None)
    return dict(
        **cell,
        deviations=sum(r["deviation_s"] is not None for r in decoded),
        recovered=len(recovered),
        recovery_s=fmean(recovered) if recovered else None,
        reward=fmean(r["reward"] for r in rows),
        worst=None
        if worst is None
        else {
            "seed": worst["seed"],
            "delay_ms": worst["delay_ms"],
            "distance_m": worst["peak_m"],
            "at_s": worst["peak_tick"] / HZ,
        },
    )


def summary(doc):
    ids = doc["manifest"]["weights"]
    cells = []
    for name, sensors, delay in product(sorted(ids), SENSORS, (*DELAYS, "both")):
        rows = [
            r
            for r in doc["rows"]
            if r["name"] == name and r["sensors"] == sensors and (delay == "both" or r["delay_ms"] == delay)
        ]
        cells.append(_cell(name, sensors, delay, rows))
    return {"sha256": _digest(doc), "manifest_sha256": _digest(doc["manifest"]), "weights": ids, "cells": cells}


def results(data):
    lines = [
        "Windows are 5 / 20 / 60 s. Each lag reuses the same 64 starts.",
        "Clear and strict hold are counts. Stable seconds and strict holds skip the first second.",
        "Recovery averages only observed returns. Peak is the worst pre-contact 3D offset.",
        "Reward includes downtime and relaunches.",
        "",
        "Model | Sensors | Lag ms | Visits | Clear | Hold | Stable s | Recovered/losses | Recovery s | Peak m @ s | Reward",
        "---|---:|---:|---:|---|---|---|---:|---:|---|---:",
    ]
    for row in data["cells"]:
        windows = [
            " / ".join(format(row[f"{kind}_{s}s"], fmt) for s in WINDOWS)
            for kind, fmt in (("clear", "d"), ("sustained", "d"), ("held", ".3f"))
        ]
        worst = row["worst"]
        peak = f"{worst['distance_m']:.3f} @ {worst['at_s']:.2f}" if worst else "—"
        recovery = f"{row['recovery_s']:.3f}" if row["recovered"] else "—"
        lines.append(
            " | ".join(
                map(
                    str,
                    (
                        row["name"],
                        row["sensors"],
                        row["delay_ms"],
                        row["visits"],
                        *windows,
                        f"{row['recovered']}/{row['deviations']}",
                        recovery,
                        peak,
                        f"{row['reward']:.4f}",
                    ),
                )
            )
        )
    return "\n".join([*lines, "", f"Panel SHA-256 {data['sha256']}"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--weight", action="append", default=[], metavar="LABEL=FILE.npz")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--verify", action="store_true", help="Compare checkpoint hashes offline")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs < 1 or (args.verify and not args.weight):
        parser.error("Use a positive job count and supply all --weight entries with --verify")
    paths = {}
    for pair in args.weight:
        name, _, file = pair.partition("=")
        if not _label(name) or not file or name in paths:
            parser.error("Expected distinct public LABEL=FILE entries")
        paths[name] = Path(file)
    weights = {name: path.read_bytes() for name, path in paths.items()}
    if not weights or args.verify:
        doc = validate(args.out, weights or None)
    else:
        doc = write(args.out, weights, args.jobs)
    data = summary(doc)
    print(json.dumps(data, indent=2, allow_nan=False) if args.json else results(data))


if __name__ == "__main__":
    main()
