"""Measure complete Round 10 CPU decisions on matched closed-loop visits."""

import argparse
import hashlib
import json
import os
import re
from datetime import UTC, datetime
from functools import partial
from time import perf_counter_ns, process_time_ns

import numpy as np

from .. import motion_check, proposal_sampling
from ..attention import latency, model_latency
from ..context import ContextAgent
from . import choices, scoring, spec, visits

FOLDER = spec.CACHE / "timing"
SOURCE = spec.FOLDER / "data/timing.json.gz"
PAGE = spec.FOLDER / "timing.md"
LAYOUTS = {"rover": (2, 2), "arm": (8, 2), "quad": (38, 4), "wheel": (3, 1)}
ORDER = 11016
LABELS = ("busy", "repeat")
WARMUP = 50
MODE = "radius-square"
P = visits.protocol(choices.ALL)


def settings():
    return {
        "order": ORDER,
        "warmup": WARMUP,
        "ticks": latency.TICKS,
        "deadline_ns": latency.DEADLINE,
        "decisions": latency.BLOCK,
        "proposals": 5000,
        "policy": MODE,
        "phases": list(latency.PHASES),
        "threads": dict.fromkeys(latency.THREADS, "1"),
    }


def schedule():
    """Each fit sees one body. Randomize blocks and independently randomize methods in each."""
    rng = np.random.default_rng(ORDER)
    for pos in rng.permutation(len(spec.FITS)).tolist():
        init = spec.FITS[pos]
        body = tuple(LAYOUTS)[pos % len(LAYOUTS)]
        for idx in rng.permutation(len(choices.ALL)).tolist():
            yield init, body, latency.SEED + pos, choices.ALL[idx]


def fingerprint(menus):
    h = hashlib.sha256()
    for menu in menus:
        h.update(np.asarray(menu, dtype="<f8", order="C"))
    return h.hexdigest()


def measure(net, name, seed):
    """Match command_interval.visit including the specialized controller factory."""
    body = motion_check.body(name, seed)
    if (len(body.observation), body.motors) != LAYOUTS[name]:
        raise ValueError("Unexpected sensor or motor count")
    make = getattr(net, "make_agent", None)
    agent = ContextAgent(net, "frozen", seed) if make is None else make(seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    step = partial(body.step, ticks=latency.TICKS)
    offered = []

    def proposals():
        for menu in proposal_sampling.menus(seed, body.motors, MODE):
            offered.append(menu)
            yield menu

    menus = proposals()
    phases = np.empty((latency.BLOCK, len(latency.PHASES)), dtype=np.int64)
    wall_start, cpu_start = perf_counter_ns(), process_time_ns()
    for i in range(len(phases)):
        before, count, phases[i] = latency._cycle(agent, body, step, before, menus)
        if count != 19 + 2 * (i % 2):
            raise ValueError("Wrong number of proposals")
    cpu_ns, wall_ns = process_time_ns() - cpu_start, perf_counter_ns() - wall_start
    if next(menus, None) is not None or not np.isfinite(before).all():
        raise ValueError("Unexpected visit length or observation")
    return {"wall_ns": wall_ns, "cpu_ns": cpu_ns, "samples_ns": phases.tolist(), "menus": fingerprint(offered)}


def collect(label):
    data = {
        **model_latency.machine(),
        **settings(),
        "label": label,
        "logical_cpus": os.cpu_count(),
        "start": datetime.now(UTC).isoformat(),
        "runs": [],
    }
    for init, name, seed, case in schedule():
        net, digest = visits.controller(P, visits.FOLDER, init, case)
        row = {"init": init, "name": name, "seed": seed, "case": case, "sha256": digest, "load1": os.getloadavg()[0]}
        row.update(measure(net, name, seed))
        data["runs"].append(row)
        if len(data["runs"]) % len(choices.ALL) == 0:
            print(
                f"{len(data['runs'])} visits complete, latest block {init} {name}, load {row['load1']:.1f}", flush=True
            )
    data["end"] = datetime.now(UTC).isoformat()
    FOLDER.mkdir(parents=True, exist_ok=True)
    model_latency.write(FOLDER / f"{label}.json.gz", data)
    return data


def validate(data):
    """Check all visits offline, replaying only the seeded proposal generator."""
    if any(data.get(k) != v for k, v in settings().items()) or data["label"] not in LABELS:
        raise ValueError("Unexpected timing settings")
    if len(data["affinity"]) != 1 or not 0 <= data["affinity"][0] < data["logical_cpus"]:
        raise ValueError("Expected one logical CPU")
    elapsed = (datetime.fromisoformat(data["end"]) - datetime.fromisoformat(data["start"])).total_seconds()
    if elapsed <= 0 or len(data["runs"]) != len(choices.ALL) * len(spec.FITS):
        raise ValueError("Incomplete timing run")

    menus, weights, rows = {}, {}, {}
    for expected, visit in zip(schedule(), data["runs"], strict=True):
        init, name, seed, case = expected
        if tuple(visit[k] for k in ("init", "name", "seed", "case")) != expected:
            raise ValueError("Unexpected weight, layout or trial order")
        if seed not in menus:
            options = list(proposal_sampling.menus(seed, LAYOUTS[name][1], MODE))
            sizes = list(map(len, options))
            if sizes != [19, 21] * (latency.BLOCK // 2) or sum(sizes) != data["proposals"]:
                raise ValueError("Unexpected proposal budget")
            menus[seed] = fingerprint(options)
        if visit["menus"] != menus[seed]:
            raise ValueError("Commands differ from the matched visit")
        if not re.fullmatch("[0-9a-f]{64}", visit["sha256"]):
            raise ValueError("Invalid weight fingerprint")
        weights[init, case] = visit["sha256"]
        raw = np.asarray(visit["samples_ns"])
        if (
            raw.shape != (latency.BLOCK, len(latency.PHASES))
            or raw.dtype.kind != "i"
            or np.any(raw <= 0)
            or np.any(raw > np.iinfo(np.int64).max // raw.size)
        ):
            raise ValueError("Expected a complete visit of integer phase durations")
        if (
            not 0 <= visit["load1"] < np.inf
            or type(visit["wall_ns"]) is not int
            or type(visit["cpu_ns"]) is not int
            or visit["cpu_ns"] <= 0
            or raw.sum() > visit["wall_ns"]
        ):
            raise ValueError("Invalid elapsed visit time or host load")
        rows[case, init] = raw
    for init in spec.FITS:
        if len({weights[init, c] for c in ("original", "prior", "recent")}) != 1:
            raise ValueError("Inconsistent original model")
    if sum(v["wall_ns"] for v in data["runs"]) > elapsed * 1e9:
        raise ValueError("Elapsed visits exceed the measurement interval")
    return weights, np.array([[rows[c, i] for i in spec.FITS] for c in choices.ALL])


def training_weights():
    """Reconstruct evaluation fingerprints from the published training records."""
    data = model_latency.read(SOURCE.with_name("training.json.gz"))
    weights = {(r["init"], r["role"]): r["sha256"] for r in data["base"]}
    if len(weights) != len(data["base"]) or set(weights) != {(i, c) for i in spec.FITS for c in spec.SOURCES}:
        raise ValueError("Incomplete base weights")
    for init in spec.FITS:
        weights[init, "prior"] = weights[init, "recent"] = weights[init, "original"]
    for row in data["post"]:
        key = row["init"], row["case"]
        if key in weights or row["base"] != weights[row["init"], "original"]:
            raise ValueError("Unexpected post-training weights")
        weights[key] = scoring.key(row["base"], row["case"], row["sha256"])
    return weights


def visit_weights():
    """Optional independent link to driving evidence. The timing check can stand alone."""
    runs = model_latency.read(SOURCE.with_name("visits.json.gz"))["runs"]
    output = {}
    for row in runs:
        key = row["init"], row["case"]
        if key in output or tuple(row["recipe"]) != P.CASES[row["case"]]:
            raise ValueError("Unexpected or duplicate driving recipe")
        output[key] = row["sha256"]
    return output


def metrics(ns):
    """Summarize elapsed wall time in milliseconds, testing misses before rounding."""
    return [
        *(f"{x / 1e6:.3f}" for x in np.percentile(ns, (50, 95, 99))),
        f"{ns.max() / 1e6:.3f}",
        str(np.sum(ns > latency.DEADLINE)),
    ]


def controller(raw):
    """Exclude physics and sum within each decision before taking any quantiles."""
    return raw[..., [0, 1, 3]].sum(-1)


def table(*cells):
    return "| " + " | ".join(cells) + " |"


def section(data, raw):
    runs = data["runs"]
    serialized = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    digest = hashlib.sha256(serialized).hexdigest()
    loads = np.array([v["load1"] for v in runs])
    wall = sum(v["wall_ns"] for v in runs) / 1e9
    cpu = sum(v["cpu_ns"] for v in runs) / 1e9
    all_cycles = controller(raw)
    first, warm = all_cycles[..., 0], all_cycles[..., WARMUP:]
    loop = raw.sum(-1)
    peak = np.unravel_index(warm.argmax(), warm.shape)
    title = "During parallel experiments" if data["label"] == "busy" else "Repeat measurement"
    lines = [
        f"## {title}",
        "",
        (
            f"**{np.sum(all_cycles > latency.DEADLINE):,} of {all_cycles.size:,} controller decisions exceeded 80 ms.** "
            f"After the warm-up, {np.sum(warm > latency.DEADLINE):,} of {warm.size:,} warm decisions exceeded it. "
            f"The slowest warm decision took {warm.max() / 1e6:.3f} ms on "
            f"{tuple(LAYOUTS)[peak[1] % len(LAYOUTS)]} with `{choices.ALL[peak[0]]}` "
            f"(fit {spec.FITS[peak[1]]}, decision {peak[2] + WARMUP + 1})."
        ),
        "",
        (
            f"{data['start'][:19]} to {data['end'][:19]} UTC. One math thread on logical CPU {data['affinity'][0]} "
            f"of {data['logical_cpus']} on {data['cpu']}. Python {data['python']}, NumPy {data['numpy']}, "
            f"{data['blas']['name']} {data['blas']['version']}. The one-minute system load average at visit starts "
            f"ranged from {loads.min():.2f} to {loads.max():.2f}. The visit loops took {wall:.2f} s of elapsed "
            f"time and {cpu:.2f} s of process CPU time, including physics."
        ),
        "",
        "All durations below are milliseconds. Misses count decisions strictly over 80 ms.",
        "",
        "| Decisions | Count | p50 | p95 | p99 | Max | Misses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, x in (
        ("First, including menu bank", first),
        ("All controller cycles", all_cycles),
        ("Warm controller cycles", warm),
        ("Warm, 19 options", warm[..., ::2]),
        ("Warm, 21 options", warm[..., 1::2]),
        ("All including physics", loop),
    ):
        lines.append(table(label, f"{x.size:,}", *metrics(x)))
    lines += [
        "",
        "### Time by controller",
        "",
        (
            "Percentiles and warm maximum use 2,400 decisions per method. The last two columns include "
            "all 3,000 decisions per method, including the initial menu bank and all warm-up cycles."
        ),
        "",
        "| Method | p50 | p95 | p99 | Warm max | Warm misses | All max | All misses |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, case in enumerate(choices.ALL):
        lines.append(table(f"`{case}`", *metrics(warm[i]), *metrics(all_cycles[i])[-2:]))
    if np.any(all_cycles > latency.DEADLINE):
        lines += [
            "",
            "### Decisions over 80 ms",
            "",
            (
                "Decision numbers start at one. Each row gives the controller phases in milliseconds. "
                "The last column subtracts process CPU time from elapsed time for the **whole visit** "
                "of 250 decisions. A large difference is consistent with waiting for CPU time, "
                "but it cannot identify why a particular decision ran long."
            ),
            "",
            "| Method | Layout | Fit | Decision | Menu | Predict and choose | Observe | Total | Visit elapsed − CPU |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for visit in runs:
            samples = np.asarray(visit["samples_ns"])
            elapsed = controller(samples)
            for idx in np.flatnonzero(elapsed > latency.DEADLINE):
                lines.append(
                    table(
                        f"`{visit['case']}`",
                        visit["name"].title(),
                        str(visit["init"]),
                        str(idx + 1),
                        *(f"{samples[idx, j] / 1e6:.3f}" for j in (0, 1, 3)),
                        f"{elapsed[idx] / 1e6:.3f}",
                        f"{(visit['wall_ns'] - visit['cpu_ns']) / 1e6:.3f}",
                    )
                )
    lines += [
        "",
        "### Time by layout",
        "",
        (
            "Each warm row pools 13,200 cycles across 22 methods. Sensors exclude the reward channel. "
            "The last four columns give individual phase medians. Physics is separate from controller time."
        ),
        "",
        "| Layout, sensors/motors | p50 | p95 | p99 | Max | Misses | Menu | Predict and choose | Observe | Physics |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, (name, (sensors, motors)) in enumerate(LAYOUTS.items()):
        selected = raw[:, i :: len(LAYOUTS), WARMUP:]
        phases = np.median(selected, axis=(0, 1, 2))
        lines.append(
            table(
                f"{name.title()} {sensors}/{motors}",
                *metrics(controller(selected)),
                *(f"{phases[j] / 1e6:.3f}" for j in (0, 1, 3, 2)),
            )
        )
    return [*lines, "", f"Run SHA-256 over compact, sorted JSON is `{digest}`."]


def report(datasets, *, expected=None):
    """Regenerate the page using only the archive and the deterministic menu generator."""
    if [d["label"] for d in datasets] not in (["busy"], ["repeat"], ["busy", "repeat"]):
        raise ValueError("Provide unique measurements in collection order")
    lines = [
        "# Round 10 · Do the controllers fit the 80 ms interval?",
        "",
        (
            "[Study protocol](protocol.md) · [Raw nanosecond samples](data/timing.json.gz) · "
            "[Measurement code](../../lab/continual/trust/timing.py)"
        ),
        "",
        (
            "These measurements cover local CPU control in the simulator. The clock includes menu generation, "
            "the controller’s normal prediction, feedback adjustment and action selection, plus reading the completed "
            "observation and updating memory. The physics step has its own timer. Startup, model loading, rendering, "
            "network traffic and physical sensor or actuator delays are outside the controller measurement."
        ),
        "",
    ]
    for data in datasets:
        weights, raw = validate(data)
        if expected is not None and weights != expected:
            raise ValueError("Controller weights differ across measurements or driving records")
        expected = weights
        lines += section(data, raw) + [""]
    lines += [
        "## How to read these timings",
        "",
        (
            "Each run includes all 22 methods and all twelve fits, 1000–1011. For a fit, each controller starts "
            "on the same body with the same seed and identical command menus. The model drives itself and observes "
            "the consequences of its own choices. Readings can diverge. The baseline, prior and cross-feature "
            "controllers use their ordinary evaluation implementations. The 3D inspector and comparison ghost "
            "would add work."
        ),
        "",
        (
            "Each visit covers 20 simulated seconds without waiting between commands. Every decision offers 19 or "
            "21 proposals in alternation. That gives 5,000 commands per visit, 250 decisions and four 20 ms "
            "physics ticks per decision. Predictions look two decisions ahead. The first 50 decisions warm up "
            "the controller from empty memory. The remaining 200 form the warm sample. The separate first-decision "
            "figure includes generating the proposal bank, which recurs only at a new visit here."
        ),
        "",
        (
            "For fit 1000 plus offset i the starting seed is 44004 + i. Layouts rotate in the order Rover, "
            "Arm, Quad and Wheel. Wheel is from the transfer group. Each layout therefore has three starts "
            "per method. Layout differences can also reflect the assigned weights and starts. Random seed 11016 "
            "shuffles fit order and independently shuffles controller order inside each fit."
        ),
        "",
        (
            "The timer uses `perf_counter_ns` and includes time spent waiting for CPU scheduling inside each phase. "
            "We add the three controller phases per decision before computing percentiles. Misses use the exact "
            "80,000,000 ns threshold. We retain every sample. Repeated decisions share a controller and a trajectory."
        ),
        "",
    ]
    if any(d["label"] == "busy" for d in datasets):
        lines += [
            (
                "The parallel run overlapped other training and simulation work. CPU affinity restricts the timing "
                "process to one logical CPU. Other processes may share that CPU, its sibling, cache and memory bandwidth. "
                "System load averages give context and do not measure contention on a particular core."
            ),
            "",
        ]
    lines += [
        (
            "These are observed elapsed times. A finite sample on a general-purpose OS cannot bound future worst-case "
            "latency, certify hard real-time performance or establish small speed differences between methods."
        ),
        "",
        "## Reproduce",
        "",
        (
            "The offline check matches the [training records](data/training.json.gz), regenerates the proposed "
            "command fingerprints, validates the phase samples and schedule, "
            "and rebuilds this page. It requires no training cache or GPU. Add `--visits` when the full driving "
            "archive is installed to cross-check every checkpoint fingerprint."
        ),
        "",
        "```sh",
        ".venv/bin/python -W error -m lab.continual.trust.timing --check",
        "```",
        "",
        (
            "For another measurement, restore the 1000–1011 base and post-training files under "
            "`lab/.cache/r10/`. Pick one available logical CPU. The published run used CPU "
            f"{datasets[0]['affinity'][0]}. Run after training and evaluation have stopped to reduce contention. "
            "The repeat stays in the local timing cache and leaves the published measurements unchanged."
        ),
        "",
        "```sh",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        f"taskset -c {datasets[0]['affinity'][0]} .venv/bin/python -W error -m lab.continual.trust.timing --collect repeat",
        ".venv/bin/python -W error -m lab.continual.trust.timing --inspect repeat",
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", choices=LABELS, help="Record a fresh pinned measurement in the local cache")
    mode.add_argument("--inspect", choices=LABELS, nargs="+", help="Display cached measurements without publishing")
    mode.add_argument("--publish", choices=LABELS, nargs="+", help="Rebuild the page and archive from cached runs")
    mode.add_argument("--check", action="store_true", help="Verify the archived timings and page offline")
    parser.add_argument("--visits", action="store_true", help="Match weights to the optional complete visit archive")
    args = parser.parse_args()
    if args.collect:
        datasets = [collect(args.collect)]
    elif args.check:
        datasets = model_latency.read(SOURCE)
    else:
        datasets = [model_latency.read(FOLDER / f"{label}.json.gz") for label in args.inspect or args.publish]
    weights = training_weights() if args.check or args.publish or args.visits else None
    if args.visits and weights != visit_weights():
        raise ValueError("Training and driving weights differ")
    content = report(datasets, expected=weights)
    if args.publish:
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        model_latency.write(SOURCE, datasets)
        PAGE.write_text(content)
    elif args.inspect:
        print(content)
    elif args.check and PAGE.read_text() != content:
        raise ValueError("Timing page differs from the archived measurements")
    else:
        print(f"Verified {sum(len(d['runs']) for d in datasets)} complete controller visits")


if __name__ == "__main__":
    main()
