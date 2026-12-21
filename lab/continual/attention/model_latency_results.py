"""Rebuild CPU controller timing tables from the integer phase samples and training records."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import file_trials
from . import latency, trust
from . import model_latency as study

SUMMARY = study.SOURCE.with_suffix("")
OUTPUT = trust.FOLDER / "model-latency.md"
LAYOUTS = {"rover": "Rover", "arm": "Arm", "quad": "Quad", "generated": "Generated"}
TITLES = {
    "motion": ("Joint motion predictors", "motion.md"),
    "horizon": ("Motion history on 256-command visits", "horizon-results.md"),
    "scale": ("Training scale and feedback rules", "scale-protocol.md"),
}


def identities():
    """Resolve each timed file against the fit and the exact frozen assessment."""
    expected = {}
    for group, module in study.STUDIES.items():
        published = json.loads(module.SOURCE.read_text())
        fitted = published["training"] if group == "scale" else published["runs"]
        rows = [r for r in fitted if r["init"] == study.INIT]
        trials = [r for r in published["runs"] if r["init"] == study.INIT]
        if [r["case"] for r in rows] != list(module.CASES) or [r["case"] for r in trials] != list(study.CASES[group]):
            raise ValueError(f"Unpaired checkpoints or visits for {group}")
        by_case = {r["case"]: r for r in rows}
        for r in trials:
            case = r["case"]
            key, _, _ = study.source(group, case)
            identity = study.identity(group, case, by_case[key])
            if identity["sha256"] != r["sha256"] or not re.fullmatch("[0-9a-f]{64}", r["sha256"]):
                raise ValueError("Training and assessment weights differ")
            expected[group, case] = identity
    return expected


def layout(name, row):
    """Compute each decision total before taking percentiles. Keep physics separate."""
    cold = np.asarray(row["cold_ns"])
    raw = np.asarray(row["samples_ns"])
    if (
        (row["sensors"], row["motors"]) != latency.LAYOUTS[name]
        or (row["prefill"], row["warmup"]) != (study.PREFILL, study.WARMUP)
        or cold.shape != (len(latency.PHASES),)
        or raw.shape != (study.SAMPLES, len(latency.PHASES))
        or any(a.dtype.kind != "i" or np.any(a < 0) or np.any(a > np.iinfo(np.int64).max // 4) for a in (cold, raw))
    ):
        raise ValueError(f"Invalid phase measurements on {name}")
    us = latency.summarize(raw, row["warmup"])
    return {
        "cold_us": float((cold.sum() - cold[latency.PHASES.index("physics")]) / 1000),
        "cold_loop_us": float(cold.sum() / 1000),
        "us": us,
    }


def summarize(data):
    if (
        any(data.get(k) != v for k, v in study.settings().items())
        or len(data["affinity"]) != 1
        or [(r["study"], r["case"]) for r in data["runs"]] != list(study.schedule())
    ):
        raise ValueError("Changed timing protocol or incomplete collection")
    expected = identities()
    start = datetime.fromisoformat(data["start"])
    end = datetime.fromisoformat(data["end"])
    runs = []
    for row in data["runs"]:
        identity = expected[row["study"], row["case"]]
        now = datetime.fromisoformat(row["start"])
        if (
            any(row[k] != v for k, v in identity.items())
            or list(row["layouts"]) != list(latency.LAYOUTS)
            or not start <= now <= end
            or not 0 <= row["load1"] < np.inf
        ):
            raise ValueError("Timing record differs from the training file, layout schedule or time interval")
        start = now
        layouts = {name: layout(name, r) for name, r in row["layouts"].items()}
        runs.append({**identity, "start": row["start"], "load1": row["load1"], "layouts": layouts})
    return {**data, "runs": runs}


def name(key):
    return key.replace("-", " ").replace("/fixed8", " · fixed 8").replace("/adaptive", " · adaptive").capitalize()


def label(record):
    r, body, _ = record
    return f"{name(r['case'])} ({r['study']}) on {LAYOUTS[body]}"


def table(fields):
    return "| " + " | ".join(fields) + " |"


def matched_sizes(runs):
    """Same visits, number of passes and minibatch size at every capacity."""
    for size in study.scale.SIZES:
        group = [r for (source, case), r in runs.items() if source == "scale" and case.startswith(size + "-")]
        if len(group) != 6:
            raise ValueError(f"Incomplete size comparison for {size}")
        weights = [r["parameters"] for r in group]
        fields = [size.title(), f"{min(weights):,}–{max(weights):,}"]
        for layout_name in LAYOUTS:
            highest = max(r["layouts"][layout_name]["us"]["controller"]["p99"] for r in group)
            fields.append(f"{highest / 1000:.3f}")
        yield table(fields)


def report(summary, *, published=True):
    runs = {(r["study"], r["case"]): r for r in summary["runs"]}
    cells = [(r, key, v) for r in runs.values() for key, v in r["layouts"].items()]

    def worst(phase, field):
        return max(cells, key=lambda x: x[2]["us"][phase][field])

    def total(phase, field):
        return sum(row["us"][phase][field] for _, _, row in cells)

    tail = worst("controller", "p99")
    peak = worst("controller", "max")
    refill = worst("refill", "max")
    loop = worst("loop", "max")
    first = max(cells, key=lambda x: x[2]["cold_us"])
    count = total("controller", "n")
    misses = total("controller", "misses")
    cold = sum(r["cold_us"] > latency.DEADLINE / 1000 for _, _, r in cells)
    elapsed = datetime.fromisoformat(summary["end"]) - datetime.fromisoformat(summary["start"])
    lines = [
        "# Can the trained controllers choose an action within 80 ms?",
        "",
        f"**{misses:,} of {count:,} warm decisions exceeded 80 ms.**",
        f"The highest per-layout p99 was {tail[2]['us']['controller']['p99'] / 1000:.3f} ms",
        f"for {label(tail)}. The slowest decision took {peak[2]['us']['controller']['max'] / 1000:.3f} ms",
        f"for {label(peak)}. Among {len(cells)} first decisions, {cold} exceeded 80 ms.",
        f"The slowest first decision took {first[2]['cold_us'] / 1000:.3f} ms for {label(first)}.",
        "",
        "The controller time includes creating the menu, fitting the reward",
        "correction, predicting and scoring two steps for every candidate,",
        "choosing a command, reading the outcome and updating memory.",
        "The simulator runs separately. Including it,",
        f"{total('loop', 'misses'):,} warm loops exceeded 80 ms. The longest took",
        f"{loop[2]['us']['loop']['max'] / 1000:.3f} ms for {label(loop)}.",
        "",
        "## How did model size affect decision time?",
        "",
        "These four groups used the same 32,768 generated visits, eight passes",
        "and batches of 256. Each cell gives the **highest p99 in milliseconds**",
        "among the three motion models and two feedback rules at that size.",
        "The separate replay and fresh-data controls appear below. This table",
        "describes the cost of choosing actions. The control trials measure",
        "whether those actions helped.",
        "",
        "| Size | Weights | Rover | Arm | Quad | Generated |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *matched_sizes(runs),
        "",
        "## Decision times for every trained controller",
        "",
        "Each cell shows **p50 / p95 / p99 in milliseconds** over 1,000 warm",
        "decisions. Maximum and misses span the four layouts for one controller.",
        "Column headings give sensor and motor counts. A generated 30-sensor,",
        "eight-motor layout tests computation on a synthetic sliding body.",
    ]
    for group, (title, link) in TITLES.items():
        lines += [
            "",
            f"### [{title}]({link})",
            "",
            "| Model | Weights | Rover 2/2 | Arm 8/2 | Quad 38/4 | Generated 30/8 | Max ms | Misses |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key in study.CASES[group]:
            r = runs[group, key]
            costs = [r["layouts"][body]["us"]["controller"] for body in LAYOUTS]
            fields = [name(key), f"{r['parameters']:,}"]
            fields.extend(" / ".join(f"{c[k] / 1000:.3f}" for k in ("p50", "p95", "p99")) for c in costs)
            fields.extend([f"{max(c['max'] for c in costs) / 1000:.3f}", str(sum(c["misses"] for c in costs))])
            lines.append(table(fields))

    lines += [
        "",
        "## Where did the time go?",
        "",
        "For each layout, take the controller with the highest warm p99.",
        "First includes the initial menu bank. The next four columns give",
        "separate warm medians. Loop p99 includes physics. Durations are",
        "milliseconds. We sum phases within each cycle before taking percentiles.",
        "",
        "| Layout | Controller | First | Menu | Choose | Read and update | Physics | Loop p99 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for body, title in LAYOUTS.items():
        r, _, v = max((x for x in cells if x[1] == body), key=lambda x: x[2]["us"]["controller"]["p99"])
        fields = [title, r["study"] + " / " + r["case"], f"{v['cold_us'] / 1000:.3f}"]
        fields.extend(f"{v['us'][k]['p50'] / 1000:.3f}" for k in ("menu", "choose", "observe", "physics"))
        lines.append(table([*fields, f"{v['us']['loop']['p99'] / 1000:.3f}"]))

    lines += [
        "",
        f"Menus with 19 candidates accounted for {total('menu19', 'misses'):,} warm deadline misses.",
        f"Menus with 21 accounted for {total('menu21', 'misses'):,}. The longest menu bank",
        f"refill took {refill[2]['us']['refill']['max'] / 1000:.3f} ms. Refills affect only four of",
        "every 1,000 warm cycles, so a p99 alone can hide their cost.",
    ]
    if misses or cold:
        lines += [
            "",
            "## Which controllers missed the deadline?",
            "",
            "| Study | Controller | Layout | First ms | Warm p99 ms | Warm max ms | Warm misses |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for r, body, v in cells:
            d = v["us"]["controller"]
            if d["misses"] or v["cold_us"] > latency.DEADLINE / 1000:
                lines.append(
                    f"| {r['study']} | {r['case']} | {LAYOUTS[body]} | {v['cold_us'] / 1000:.3f} | "
                    f"{d['p99'] / 1000:.3f} | {d['max'] / 1000:.3f} | {d['misses']} |"
                )
    loads = [r["load1"] for r in summary["runs"]]
    concurrent = [
        "Other research jobs used the GPU and other CPU cores during this run.",
        "The separate training and evaluation jobs avoided the timing core and",
        "its sibling.",
    ]
    lines += [
        "",
        "## Conditions and limits",
        "",
        f"On {summary['start'][:10]}, one Python process ran for {elapsed.total_seconds() / 60:.1f} minutes on CPU",
        f"{summary['affinity'][0]} of an {summary['cpu']}. Python {summary['python']}, NumPy {summary['numpy']}",
        f"and {summary['blas']['name']} {summary['blas']['version']} used single-thread settings.",
        *(concurrent if published else []),
        "The one-minute system load average at the start of each",
        f"configuration ranged from {min(loads):.1f} to {max(loads):.1f}. Other processes, shared",
        "memory traffic and CPU clock changes can affect elapsed time.",
        "All warm samples, including the slowest, remain in the statistics.",
        "",
        "We used training seed 341 for all 36 files. The 18 scale files each",
        "ran with fixed and adaptive feedback, giving 54 configurations.",
        "Every file was matched to its training and evaluation records by",
        "SHA-256. We shuffled checkpoint order with seed 7315, keeping the",
        "two feedback rules together in randomized order for each scale file.",
        "The controllers ran their ordinary NumPy inference paths on the CPU.",
        "",
        "Every layout started at seed 44004 with 128 identical random commands",
        "for all models. This filled even the longest memory before any timed",
        "choice. The first decision includes a menu refill but excludes process",
        "startup, checkpoint loading and prefill. Of the 50 warm-up decisions",
        "we saved the first separately and discarded the other 49. The next",
        "1,000 decisions included",
        "500 menus each of 19 and 21 commands, with four bank refills. Each",
        "model followed its own actions continuously after prefill.",
        "",
        "Times come from `perf_counter_ns` with no deliberate waits. A miss means",
        "the controller needed more than 80,000,000 ns before rounding.",
        "This measures local",
        "software cost and excludes real sensor and motor transport, rendering",
        "and network delays. One run cannot guarantee a real-time deadline or",
        "resolve small speed differences between otherwise similar controllers.",
        "",
        "## Reproduce",
        "",
        "Recompute all [timing summaries](./data/model-latency.json) from the",
        "[compressed nanosecond samples](./data/model-latency.json.gz) and the",
        "three published studies. This check needs no model files.",
        "",
        "```sh",
        ".venv/bin/python -m lab.continual.attention.model_latency_results --check",
        "```",
        "",
        "For a new measurement, recreate the 341 checkpoints and their adjacent",
        "training records in the [default cache folders](reproduce.md), then pin",
        "one available CPU. The output stays separate from the published run.",
        "The comparison requires the exact archived weights. A different GPU",
        "training trajectory can fail that check even with the same seed.",
        "",
        "```sh",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        "dir=$(mktemp -d)",
        'taskset -c 6 .venv/bin/python -m lab.continual.attention.model_latency --folder "$dir"',
        '.venv/bin/python -m lab.continual.attention.model_latency_results --inspect "$dir/model-latency.json.gz"',
        "```",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--inspect", type=Path)
    mode.add_argument("--publish", type=Path)
    args = parser.parse_args()
    source = args.publish or args.inspect or study.SOURCE
    summary = summarize(study.read(source))
    summary["raw_sha256"] = file_trials.fingerprint(source)
    content = report(summary, published=not args.inspect)
    if args.check:
        if summary != json.loads(SUMMARY.read_text()) or content != OUTPUT.read_text():
            raise SystemExit("Regenerate the controller timings report")
        print(f"Verified {len(summary['runs'])} controllers")
    elif args.inspect:
        print(content)
    else:
        study.SOURCE.write_bytes(source.read_bytes())
        SUMMARY.write_text(json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n")
        OUTPUT.write_text(content)
