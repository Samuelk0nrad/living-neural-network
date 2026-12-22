"""Measure the first sensor-selection fits on the same four controller layouts as Round 7."""

import argparse
import json
from datetime import UTC, datetime

from ..attention import latency, model_latency, model_latency_results
from . import evaluate, report, study, validate

P = evaluate.Protocol("selection", "original")
INIT = P.INITS[0]
SOURCE = P.source.with_name("selection-times.json.gz")
PAGE = study.FOLDER / "selection-times.md"


def collect():
    records = {row["role"]: row for row in study.records(P.folder, P.PRIMARY, [INIT])}
    data = {**model_latency.machine(), **model_latency.settings(), "init": INIT, "runs": []}
    data["start"] = datetime.now(UTC).isoformat()
    for key in P.PRIMARY:
        net, digest = evaluate.controller(P, P.folder, INIT, key)
        if records[key]["sha256"] != digest:
            raise ValueError("Unexpected timing weights")
        layouts = latency.measure(
            net, latency.SEED, samples=model_latency.SAMPLES, warmup=model_latency.WARMUP, prefill=model_latency.PREFILL
        )
        stats = [row.pop("us")["controller"] for row in layouts.values()]
        data["runs"].append({"case": key, "sha256": digest, "layouts": layouts})
        print(key, "worst p99 in ms", max(r["p99"] for r in stats) / 1000, flush=True)
    data["end"] = datetime.now(UTC).isoformat()
    return data


def summarize(data, archive):
    validate._check_settings(data, {**model_latency.settings(), "init": INIT})
    if len(data["affinity"]) != 1 or not datetime.fromisoformat(data["start"]) < datetime.fromisoformat(data["end"]):
        raise ValueError("Invalid timing host or interval")
    expected = {r["role"]: r["sha256"] for r in archive["training"] if r["init"] == INIT}
    summary = {}
    for key, row in zip(P.PRIMARY, data["runs"], strict=True):
        if row["case"] != key or row["sha256"] != expected[key] or list(row["layouts"]) != list(latency.LAYOUTS):
            raise ValueError("Wrong selection model, weights or layouts")
        summary[key] = {
            name: model_latency_results.layout(name, record)["us"]["controller"]
            for name, record in row["layouts"].items()
        }
    return summary


def markdown(data, rows):
    lines = [
        "# How much time does sensor weighting take?",
        "",
        f"One logical CPU ({data['affinity'][0]}) on {data['cpu']},",
        f"with Python {data['python']} and NumPy {data['numpy']}. One math thread.",
        "All controllers use training seed 960. Each starts with 128 recorded",
        "actions, then takes 50 warm-up decisions. Each layout contributes",
        "1,000 timed decisions, including proposal generation, forecasting,",
        "reward adaptation, selection and observing the result. Simulator time,",
        "rendering, networking and loading the weights are excluded.",
        "",
        "Cells show the 99th percentile in milliseconds per decision. Max gives",
        "the single slowest cycle across all four layouts. Misses count all",
        "cycles over 80 ms. These timings describe one machine and run.",
        "",
        *report.header("Model", "Rover · 2", "Arm · 8", "Quad · 38", "Generated · 30", "Max", "Misses"),
    ]
    for key, by_layout in rows.items():
        stats = list(by_layout.values())
        lines.append(
            report.table(
                report.NAMES[key],
                *(f"{v['p99'] / 1000:.3f}" for v in stats),
                f"{max(v['max'] for v in stats) / 1000:.3f}",
                sum(v["misses"] for v in stats),
            )
        )
    lines += [
        "",
        "Column numbers give sensor counts. The learned weighting compares",
        "all pairs. The fixed controls can use the single value or a simple",
        "mean at inference. The GPU training controls use the same matrix",
        "operations as learned weighting.",
        "",
        "[Selection experiment](selection.md) · [Raw times in nanoseconds](data/selection-times.json.gz)",
        "",
        report.LINKS,
        "",
    ]
    return "\n".join(lines)


def run(collect_fresh=False, check=False):
    data = collect() if collect_fresh else model_latency.read(SOURCE)
    output = markdown(data, summarize(data, json.loads(P.source.read_text())))
    if check:
        if PAGE.read_text() != output:
            raise ValueError("Wrong selection latency report")
    else:
        if collect_fresh:
            model_latency.write(SOURCE, data)
        PAGE.write_text(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true", help="Measure the first scheduled seed on one pinned CPU")
    mode.add_argument("--check", action="store_true", help="Recompute the page from the stored timing samples")
    args = parser.parse_args()
    run(args.collect, args.check)
