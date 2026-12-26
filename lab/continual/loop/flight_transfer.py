"""Frozen planar controllers on the public fixed-target 3D quad.

The same starts cross every file, delay and sensor set. Default validation
and reporting run offline. Only --write and --replay launch the simulator.
"""

import argparse
import gzip
import hashlib
import io
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from lab.continual.loop import hover_panel as panel

ROOT = panel.ROUND / "flight-transfer"
FILE = "visits.json.gz"
SEEDS = tuple(range(2525000, 2525032))
DELAYS, SENSORS = (0, 40), (38, 12)
BATCH, SECONDS, HZ = 8, 20, 50
TICKS = SECONDS * HZ
ORIGINAL = tuple(f"long_run-{i}" for i in range(1241, 1249))
DEMO = "long_1241"
CONTROLS = ("longer-1240-physics", "longer-1240-online")
CASES = (*ORIGINAL, DEMO, *CONTROLS)
SHA = {
    "long_run-1241": "d4582c4de318f6a58cb848fd5f55ed1c53dce768e1616786b6a0bf5d9cb7a012",
    "long_run-1242": "762c224a6958c564bf08452061666b812d9641dc05a93a72085c27b9e3e84753",
    "long_run-1243": "24b03878024a972daf17177c994596f7b8e5b11a4845263af47f2f44202db75c",
    "long_run-1244": "8c47d040407a0c5960bdf7c1e16e7e911aabbaf770147ac408951643b0317856",
    "long_run-1245": "10b9cf06c686b1bb9f9609d161116e08ec3c0dee966050a1cfe194578dc73874",
    "long_run-1246": "6ae584272cfed960410f005cfc66929023e27917b5193fc4a5c9a85c95113130",
    "long_run-1247": "5f0cc796c233782c7a5bb4e04d09590bc0ca478d34d68fc7c5f5339aeff096d9",
    "long_run-1248": "6181dbfc4e2e3660ea4da0308dc5aaeea3bad72e90c3e64802ceef7e17d71cb3",
    "long_1241": "0d77822db805c637d278d2ba0506d15169c10de9e73862a0de8fea845ac7818a",
    "longer-1240-physics": "bbdd36f1251dc5a0625d8154f89e9fc5ec9b25d9bf1285e37dc15158d3dc4425",
    "longer-1240-online": "c2b27de0563127688a1ed57594277552f81dac8b0d1e4896f4cdae8967b4b345",
}


def _require(ok, label):
    if not ok:
        raise ValueError(f"Invalid public flight transfer {label}")


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _weights(name):
    folder = "flight-budget" if name in ORIGINAL else "demonstration" if name == DEMO else "capacity"
    raw = (panel.ROUND / folder / "models" / f"{name}.npz").read_bytes()
    _require(_sha(raw) == SHA[name], f"checkpoint {name}")
    return raw


def _cable(body):
    """Signed one-based physical indices in anonymous order. Never sent to a policy."""
    plugs = body._wiring.plugs
    inputs = []
    for i, key in enumerate(("gyro", "level", "flow", "beacon", "lidar", "updown")):
        alias, order, sign = plugs[key]
        _require(alias == body._sensors[i], "sensor port")
        inputs.extend((order + len(inputs) + 1) * sign)
    alias, order, sign = plugs["rotors"]
    motors = np.empty(4, dtype=int)
    motors[body._commands[alias]] = (order + 1) * sign
    return {"inputs": np.asarray(inputs, dtype=int)[body._order].tolist(), "motors": motors.tolist()}


# Full public cable maps for the 32 fixed seeds, before any policy is run.
CABLE_SHA = "e1849db02d06c795313edb8dfb41cb8cc53e5c38f54e72272656d4afe2aa7fc5"


def _measure(body, seed, delay):
    from lab.continual.loop import hover_check as hover

    rewards = np.asarray(body.rewards)
    _require(not body._wiring.faults and rewards.shape == (TICKS // 2,), "visit")
    short = hover._physical(body.before[: 2 * HZ], 2 * HZ)
    return dict(
        seed=seed,
        delay_ms=delay,
        seconds=SECONDS,
        crashes=body.crashes,
        reward=float(rewards.mean()),
        reward_1s=float(rewards[: HZ // 2].mean()),
        reward_5s=float(rewards[: 5 * HZ // 2].mean()),
        clear_2s=short["clear"],
        held_2s=round(short["score"] * HZ),
        sustained_2s=short["sustained"],
        **hover._physical(body.before, TICKS),
    )


def _batch(task):
    from lab.continual.loop import hover_check as hover
    from lab.continual.loop import motor_diversity, policy

    name, sensors, delay, seeds = task
    _require(hover.quad.DT == 1 / HZ and hover.quad.REACH_DISTANCE == 0.4, "physics")
    net, _ = policy.load(io.BytesIO(_weights(name)))
    bodies = [motor_diversity._Launch(seed, sensors) for seed in seeds]
    cables = [_cable(body) for body in bodies]
    hover._run(net, bodies, seeds, delay, TICKS // 2)
    return cables, [_measure(body, seed, delay) for body, seed in zip(bodies, seeds, strict=True)]


def _check_row(row, seed, delay):
    _require(isinstance(row, dict) and {"clear_2s", "held_2s", "sustained_2s"} <= row.keys(), "early fields")
    rest = row.copy()
    clear, held, sustained = (rest.pop(k) for k in ("clear_2s", "held_2s", "sustained_2s"))
    panel._row(rest, delay, seed)
    before = round(rest["first_s"] * HZ) - int(not rest["clear"])
    brief = round(rest["score_5s"] * 4 * HZ)
    _require(clear is (before >= 2 * HZ), "two-second contact")
    _require(
        type(held) is int
        and 0 <= held <= max(0, min(before, 2 * HZ) - HZ)
        and 0 <= brief - held <= max(0, min(before, 5 * HZ) - 2 * HZ)
        and sustained is (held == HZ)
        and (not sustained or rest["stable_1s"]),
        "two-second stability",
    )


def _protocol():
    return {
        "version": 1,
        "batch": BATCH,
        "hz": HZ,
        "seconds": SECONDS,
        "seeds": SEEDS,
        "delays_ms": DELAYS,
        "sensors": SENSORS,
        "sha256": SHA,
        "target": "launch",
        "command_ms": 40,
        "control": "ordinary",
    }


def _validate(doc):
    _require(isinstance(doc, dict) and doc.keys() == {"protocol", "cables", "trials"}, "inventory")
    _require(_json(doc["protocol"]) == _json(_protocol()), "protocol or checkpoint identity")
    _require(_sha(_json(doc["cables"])) == CABLE_SHA, "sensor or motor cable")
    trials = doc["trials"]
    conditions = list(product(CASES, SENSORS, DELAYS))
    _require(isinstance(trials, list) and len(trials) == len(conditions), "trial count")
    for trial, (name, sensors, delay) in zip(trials, conditions, strict=True):
        _require(isinstance(trial, dict) and trial.keys() == {"name", "sensors", "delay_ms", "rows"}, "trial")
        _require(
            trial["name"] == name
            and type(trial["sensors"]) is int
            and trial["sensors"] == sensors
            and type(trial["delay_ms"]) is int
            and trial["delay_ms"] == delay,
            "trial order",
        )
        rows = trial["rows"]
        _require(isinstance(rows, list) and len(rows) == len(SEEDS), "visit count")
        for seed, row in zip(SEEDS, rows, strict=True):
            _check_row(row, seed, delay)
    return doc


def _collect(jobs):
    tasks = [
        (name, s, d, SEEDS[i : i + BATCH])
        for name, s, d, i in product(CASES, SENSORS, DELAYS, range(0, len(SEEDS), BATCH))
    ]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(_batch, tasks))
    cables, trials = {}, []
    for (name, s, d, seeds), (maps, rows) in zip(tasks, results, strict=True):
        if seeds[0] == SEEDS[0]:
            trials.append({"name": name, "sensors": s, "delay_ms": d, "rows": []})
        for seed, cable, row in zip(seeds, maps, rows, strict=True):
            # The first visit is full. The 12-wire arm drops only range readings.
            full = cables.setdefault(seed, cable)
            expected = dict(full, inputs=[k for k in full["inputs"] if abs(k) <= s])
            _require(expected == cable, "unpaired wiring")
            trials[-1]["rows"].append(row)
    return _validate({"protocol": _protocol(), "cables": list(cables.values()), "trials": trials})


def validate(out=ROOT):
    """Check all visits and public checkpoint bytes without creating a world or loading a policy."""
    raw = (Path(out) / FILE).read_bytes()
    try:
        raw = gzip.decompress(raw)
        archive = json.loads(raw)
    except (OSError, EOFError, zlib.error, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid public flight archive") from exc
    _require(isinstance(archive, dict) and archive.keys() == {"sha256", "panel"}, "archive")
    doc = archive["panel"]
    _require(_json(archive) == raw and _sha(_json(doc)) == archive["sha256"], "checksum")
    for name in CASES:
        _weights(name)
    return _validate(doc)


def write(out, jobs):
    path = Path(out) / FILE
    if path.exists():
        raise FileExistsError(path)
    doc = _collect(jobs)
    payload = _json({"panel": doc, "sha256": _sha(_json(doc))})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(gzip.compress(payload, mtime=0))
    return validate(out)


def replay(out, jobs):
    doc = validate(out)
    _require(_json(_collect(jobs)) == _json(doc), "replay mismatch")
    return doc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Run once and archive the complete study")
    mode.add_argument("--replay", action="store_true", help="Repeat the complete study and compare exactly")
    parser.add_argument("--out", type=Path, default=ROOT, help="Directory holding visits.json.gz")
    parser.add_argument("--jobs", type=int, default=1, help="CPU processes, one BLAS thread per worker")
    parser.add_argument("--json", action="store_true", help="Print all statistics as JSON")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.write:
        doc = write(args.out, args.jobs)
    elif args.replay:
        doc = replay(args.out, args.jobs)
    else:
        doc = validate(args.out)
    data = summary(doc)
    print(json.dumps(data, allow_nan=False, indent=2) if args.json else results(data), end="\n" if args.json else "")


EVENTS = ("clear_2s", "clear_5s", "clear", "stable_1s", "stable_5s", "sustained_2s", "sustained_5s", "sustained")
FIELDS = (
    "reward",
    "reward_1s",
    "reward_5s",
    "first_s",
    "stable_s",
    "stable_streak_s",
    "held_s",
    "score",
    "crashes",
    *EVENTS,
)
DRAWS = 20000


def _metrics(rows):
    result = panel._metrics(rows)
    result["clear_2s"] = sum(r["clear_2s"] for r in rows)
    result["sustained_2s"] = sum(r["sustained_2s"] for r in rows)
    result["held_s"] = result["score"] * (SECONDS - 1)
    return result


def _bootstrap(n):
    # Each row is the multiplicity of each whole block in one bootstrap draw.
    return np.random.default_rng([2525032, n]).multinomial(n, np.full(n, 1 / n), size=DRAWS) / n


def _interval(blocks, draws):
    low, high = np.quantile(draws @ blocks, (0.025, 0.975), axis=0)
    return {
        key: {
            "gain": float(v.mean()),
            "low": float(lo),
            "high": float(hi),
            "positive": int((v > 0).sum()),
            "negative": int((v < 0).sum()),
            "blocks": v.tolist(),
        }
        for key, v, lo, hi in zip(FIELDS, blocks.T, low, high, strict=True)
    }


def _paired(change, starts, fits):
    """[fit, delay, start, outcome] paired differences. Hold the other axis fixed."""
    _require(
        change.shape in [(n, len(DELAYS), len(SEEDS), len(FIELDS)) for n in (1, len(ORIGINAL))]
        and np.isfinite(change).all(),
        "paired values",
    )
    out = {"starts": _interval(change.mean((0, 1)), starts)}
    if len(change) > 1:
        out["fits"] = _interval(change.mean((1, 2)), fits)
    return out


def summary(doc):
    labels = {"uniform": [], "mixed": []}
    for seed, cable in zip(SEEDS, doc["cables"], strict=True):
        signs = np.sign(cable["motors"])
        labels["uniform" if np.all(signs == signs[0]) else "mixed"].append(seed)
    trials = {(t["name"], t["sensors"], t["delay_ms"]): t["rows"] for t in doc["trials"]}
    cells, values = {}, {}
    for key in ("original", *CASES):
        names = ORIGINAL if key == "original" else (key,)
        cells[key] = {}
        for sensors in SENSORS:
            rows = [r for name in names for d in DELAYS for r in trials[name, sensors, d]]
            cells[key][str(sensors)] = {
                "all": _metrics(rows),
                "delay": {str(d): _metrics([r for r in rows if r["delay_ms"] == d]) for d in DELAYS},
                "wiring": {k: _metrics([r for r in rows if r["seed"] in seeds]) for k, seeds in labels.items()},
            }
            values[key, sensors] = np.asarray(
                [[r[k] if k != "held_s" else r["score"] * (SECONDS - 1) for k in FIELDS] for r in rows], dtype=float
            ).reshape(len(names), len(DELAYS), len(SEEDS), len(FIELDS))
    starts, fits = _bootstrap(len(SEEDS)), _bootstrap(len(ORIGINAL))
    paired = {}
    for sensors in SENSORS:
        for left, right in (
            ("original", DEMO),
            ("original", CONTROLS[0]),
            ("original", CONTROLS[1]),
            (DEMO, ORIGINAL[0]),
            (DEMO, CONTROLS[0]),
            (DEMO, CONTROLS[1]),
        ):
            paired[f"{sensors} | {left} − {right}"] = _paired(
                values[left, sensors] - values[right, sensors], starts, fits
            )
    for name in ("original", DEMO, *CONTROLS):
        paired[f"{name} | 12 − 38"] = _paired(values[name, 12] - values[name, 38], starts, fits)
    return {"sha256": _sha(_json(doc)), "starts": labels, "cells": cells, "paired": paired}


def results(data):
    from lab.continual.loop.tables import estimate, table

    labels = data["starts"]
    cells = data["cells"]
    report = [
        "# Can planar controllers hover on the public 3D quad?",
        (
            "Each frozen file starts with fresh memory on the same 32 launches (2525000–2525031) at both "
            "0 and 40 ms motor delay. Original pools the eight 16,384-update fits. The demonstration file "
            "long_1241 and both fit-1240 controls remain separate. This comparison cannot isolate training duration."
        ),
        (
            "The target stays at launch. Clear means no contact through 2, 5 or 20 seconds. Hold requires "
            "every 20 ms tick after the first second through that horizon to precede contact and satisfy "
            "all four limits. Distance must be below 0.4 m, vertical error at most 0.2 m, speed at most "
            "0.5 m/s and tilt at most 15°. Stable counts all qualifying seconds from launch. Held counts "
            "only those after one second. Streak is the longest continuous span per visit. Times are means "
            "unless marked max. First caps contact time at 20 seconds. Reward includes downtime and relaunches."
        ),
    ]

    def row(name, r):
        def counts(keys):
            return " / ".join(str(r[k]) for k in keys)

        return (
            name,
            r["visits"],
            counts(EVENTS[:3]),
            counts(EVENTS[-3:]),
            f"{r['first_s']:.3f}",
            f"{r['stable_s']:.3f}",
            f"{r['held_s']:.4f}",
            f"{r['stable_streak_s']:.3f}",
            f"{r['longest_streak_s']:.2f}",
            f"{r['reward']:.4f}",
        )

    columns = "Group|Visits|Clear 2 / 5 / 20|Hold 2 / 5 / 20|First s|Stable s|Held s|Streak s|Max s|Reward"
    for sensors in ("38", "12"):
        report.append(f"## {sensors} sensors")
        report.append(table(columns, [row(k, v[sensors]["all"]) for k, v in cells.items()]))
        report.append(
            table(
                columns,
                [
                    row(f"{name}, {label}", values)
                    for name in ("original", DEMO, *CONTROLS)
                    for section in ("delay", "wiring")
                    for k, values in cells[name][sensors][section].items()
                    for label in [k + " ms" if section == "delay" else k]
                ],
            )
        )
    report.extend(
        (
            (
                f"Only {len(labels['uniform'])} starts have uniform motor signs "
                f"({', '.join(map(str, labels['uniform']))}). The other {len(labels['mixed'])} have mixed signs. "
                "These descriptive groups have different launches and do not isolate polarity."
            ),
            "## Paired differences",
            (
                "Both arms see motion and the beacon. The 12 − 38 comparison measures withholding 26 range wires. "
                "Subtract on each matched launch and delay before averaging. Each 95% percentile interval uses "
                "20,000 resamples of whole starts with files fixed or whole original fits with starts and comparators "
                "fixed. Each resample keeps both delays together. Neither interval captures both sources of variation. "
                "These are descriptive comparisons. A zero-width interval for a rare outcome gives no population bound."
            ),
        )
    )
    contrasts = []
    for name, axes in data["paired"].items():
        for axis, outcomes in axes.items():
            contrasts.append(
                (
                    name.replace(" | ", ", "),
                    axis,
                    *(estimate(outcomes[k], 4) for k in ("reward", "first_s", "clear_2s", "held_s", "sustained")),
                )
            )
    report.append(table("Difference|Resample|Reward|First s|Clear 2 fraction|Held s|Hold 20 fraction", contrasts))
    report.append(f"Verified panel SHA-256 `{data['sha256']}`. Use `--json` for all paired blocks and measurements.")
    return "\n\n".join(report) + "\n"


if __name__ == "__main__":
    main()
