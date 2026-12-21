"""Audit one nominated GPU file on 96 paired starts and four separate CPU timing trials."""

import argparse
import json
from datetime import datetime
from itertools import product

import numpy as np

from .. import file_results
from . import gpu_file_confirm as study
from . import latency, model_latency, model_latency_results, scale_choice, trust

OUTPUT = trust.FOLDER / "gpu-file-results.md"
REPEAT = study.TIMES.with_name("gpu-file-repeat.json")


def arrays(raw, files):
    expected = json.loads(json.dumps(study.settings(files)))
    if any(raw.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected fixed-file specification or controllers")
    grouped = {k: [] for k in study.MODELS}
    for (seed, k), row in zip(product(study.SEEDS, study.MODELS), raw["runs"], strict=True):
        if (
            row["seed"] != seed
            or row["model"] != k
            or any(row.get(field) != value for field, value in files[k].items())
        ):
            raise ValueError("Unpaired file, feedback rule or start")
        grouped[k].append(row)
    values, failures = {}, {}
    for k, rows in grouped.items():
        values[k], failures[k] = file_results.samples(rows, study.BODIES, 4, files[k]["sha256"])
        if any(t["crashes"] > 20 for r in rows for timing in expected["timings"] for t in r[timing]):
            raise ValueError("Too many incidents for a 20 s visit")
    return values, failures


def timing(raw, spec):
    """Check the timed file and reconstruct each controller decision from raw integer nanoseconds."""
    if (
        any(raw.get(k) != v for k, v in model_latency.settings().items())
        or raw["controller"] != spec
        or not isinstance(raw.get("affinity"), list)
        or len(raw["affinity"]) != 1
        or type(raw["affinity"][0]) is not int
        or raw["affinity"][0] < 0
        or list(raw["layouts"]) != list(latency.LAYOUTS)
        or datetime.fromisoformat(raw["end"]) < datetime.fromisoformat(raw["start"])
    ):
        raise ValueError("Unexpected file, CPU or timing protocol")
    layouts = {k: model_latency_results.layout(k, row) for k, row in raw["layouts"].items()}
    return {
        "cpu": raw["cpu"],
        "affinity": raw["affinity"],
        "layouts": layouts,
        "decisions": sum(r["us"]["controller"]["n"] for r in layouts.values()),
        "misses": sum(r["us"]["controller"]["misses"] for r in layouts.values()),
        "loop_misses": sum(r["us"]["loop"]["misses"] for r in layouts.values()),
        "cold_misses": sum(r["cold_us"] > latency.DEADLINE / 1000 for r in layouts.values()),
    }


def decision(changes, failures, misses):
    previous = file_results.decision(changes["candidate"], failures["gpu"]["trials"], failures["candidate"]["trials"])
    adaptive = changes["adaptive"]
    mean = all(adaptive[k]["low"] > 0 for k in ("main", "delayed"))
    losses = [k for k in (*study.BODIES, *file_results.GOALS) if adaptive[k]["high"] < -0.05]
    return {
        "mean": mean,
        "previous": previous,
        "losses": losses,
        "deadline": misses == 0,
        "recommend": mean and misses == 0,
        "promote": mean and misses == 0 and previous["promote"] and not losses,
    }


def summarize(raw, times):
    files = study.selected()
    values, failures = arrays(raw, files)
    measured = timing(times, files["gpu"])
    n = len(study.SEEDS)
    draws = np.random.default_rng(study.RESAMPLING).integers(n, size=(20_000, n))
    changes = file_results.compare(values, "gpu", study.MODELS[1:], study.SEEDS, draws)
    return {
        "chosen": "gpu",
        "controllers": files,
        "comparisons": changes,
        "failures": failures,
        "timing": measured,
        "decision": decision(changes, failures, measured["misses"]),
    }


def load():
    first = json.loads(study.TIMES.read_text())
    second = json.loads(REPEAT.read_text())
    summary = summarize(json.loads(study.SOURCE.read_text()), first)
    if (second["cpu"], second["affinity"]) != (first["cpu"], first["affinity"]) or (
        datetime.fromisoformat(second["start"]) < datetime.fromisoformat(first["end"])
    ):
        raise ValueError("Expected a second measurement on the same core")
    summary["repeat"] = timing(second, summary["controllers"]["gpu"])
    return summary


def labels(summary):
    spec = summary["controllers"]["gpu"]
    return {
        "gpu": f"{scale_choice.NAMES[spec['case']]}, fit {spec['init']}",
        "adaptive": "Adaptive 341",
        "candidate": "Fixed 460",
    }


def dashboard(summary=None):
    """Use the same chart fields as the earlier fixed-file comparisons."""
    if summary is None:
        summary = load()
    aliases = {k: k for k in study.MODELS}
    data = file_results.dashboard_rows(summary, aliases, labels(summary), len(study.SEEDS))
    return {**data, "controllers": summary["controllers"], "timing": summary["timing"]}


def report(summary):
    result = summary["decision"]
    prior = result["previous"]
    models = labels(summary)
    times = summary["timing"]

    def yes(passed):
        return "yes" if passed else "no"

    def names(keys):
        return ", ".join(file_results.NAMES[k] for k in keys) or "none"

    if result["promote"]:
        lead = f"**Recommend {models['gpu']} as the default.**"
    elif result["recommend"]:
        lead = f"**Recommend {models['gpu']} for mean reward. Keep 460 as the default.**"
    elif result["mean"]:
        lead = "**Keep the existing controllers.** The GPU file improved reward but missed the timing requirement."
    else:
        lead = "**Keep Adaptive 341 for mean reward and fixed 460 as the default.**"

    lines = [
        "# Did the selected GPU file improve on new starts?",
        "",
        lead,
        "The [registered rule](gpu-files-protocol.md) tests the [single choice](gpu-files.md).",
        "The file, feedback rule and two controls were fixed before this comparison.",
        "No retraining or runner-up substitution enters the decision.",
        "",
        "## Qualification checks",
        "",
        f"- Both primary intervals wholly above zero against Adaptive 341 — {yes(result['mean'])}",
        f"- Protected losses against Adaptive 341 — {names(result['losses'])}",
        f"- Both primary intervals wholly above zero against fixed 460 — {yes(prior['gains'])}",
        f"- Both mean gains survive dropping each body against fixed 460 — {yes(prior['stable'])}",
        f"- Higher ordinary failure totals against fixed 460 — {names(prior['increased'])}",
        f"- Protected losses against fixed 460 — {names(prior['losses'])}",
        f"- All 4,000 timed controller decisions within 80 ms — {yes(result['deadline'])}",
        "",
        "Mean reward requires both interval checks against Adaptive 341. Real-time",
        "use also requires zero missed deadlines. Replacing 460 additionally",
        "requires the [full earlier checks](../round-6/selection-protocol.md) against",
        "460 and no protected losses against Adaptive 341. A protected loss has",
        "the entire 95% interval below −0.05 on any ordinary body, ring, reversal,",
        "moving goal or either feedback benefit. Center and post-swap tank scores",
        "are separate diagnostics.",
        "",
        "## What the intervals cover",
        "",
        "All three files used starts 95000–95095. The primary means weight the",
        "seven original mechanisms equally. Tray, crane, tanks and wheel are",
        "scored separately. Together the eleven bodies and two timings give",
        "6,336 visits of 20 s each. A visit allows 250 decisions and 5,000 proposals.",
        "The extra goal checks score the final ten seconds. Benefit subtracts",
        "the same objective scored under center feedback.",
        "",
        "Each 95% interval uses 20,000 paired resamples of 96 whole starts with",
        "`default_rng(7313)`. Every body, timing and goal for a given start stays",
        "together. Paired wins count individual comparisons, so the primary",
        "denominator is 96 × 7. These intervals describe variation in starts for",
        "these specific files. They cannot establish a better training method.",
        "",
    ]
    lines.extend(file_results.tables(summary, models, heading="{} against {}", column="Controller"))
    lines += [
        "",
        "## Can this exact file run in real time?",
        "",
        f"The selected file missed {times['misses']} of {times['decisions']:,} warm controller",
        f"deadlines on {times['cpu']} with one pinned logical CPU. Each layout",
        "used 128 observations to fill memory and 50 warm-up cycles before 1,000",
        "measured decisions. The 80 ms check includes generating proposals,",
        "choosing a command and observing its consequences. Simulator physics",
        f"is separate. Including it gave {times['loop_misses']} late loops. Among four first",
        f"decisions, {times['cold_misses']} exceeded 80 ms. These extra measurements are",
        "diagnostics. Other hardware and system loads can change timing.",
        "",
        "| Layout | First ms | Median ms | p99 ms | Maximum ms | Misses |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in times["layouts"].items():
        s = row["us"]["controller"]
        lines.append(
            scale_choice.table(
                model_latency_results.LAYOUTS[name],
                *(f"{v / 1000:.4f}" for v in (row["cold_us"], s["p50"], s["p99"], s["max"])),
                s["misses"],
            )
        )
    if "repeat" in summary:
        repeat = summary["repeat"]
        worst = max(row["us"]["controller"]["max"] for row in repeat["layouts"].values()) / 1000
        lines += [
            "",
            "A separate CPU diagnostic briefly shared the timed core, using about",
            "0.65 seconds of CPU time during the first run. The decision above",
            "keeps all first-run measurements. After moving the other process we",
            "repeated the same test once as a sensitivity check. The",
            f"[repeat](./data/gpu-file-repeat.json) had {repeat['misses']} missed deadlines in",
            f"{repeat['decisions']:,} warm decisions. The slowest took {worst:.3f} ms.",
        ]
    lines += [
        "",
        "## Frozen controller identities",
        "",
        "| Model | Fit | File setting | SHA-256 |",
        "| --- | ---: | --- | --- |",
    ]
    for alias, spec in summary["controllers"].items():
        lines.append(scale_choice.table(models[alias], spec["init"], f"`{spec['case']}`", f"`{spec['sha256']}`"))
    lines += [
        "",
        "[Saved visits](./data/gpu-file-confirm.json) · [Raw timings](./data/gpu-file-latency.json) ·",
        "[Runner](../../lab/continual/attention/gpu_file_confirm.py) ·",
        "[Checks](../../lab/continual/attention/gpu_file_results.py)",
        "",
        "Check with `.venv/bin/python -m lab.continual.attention.gpu_file_results --check`.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report(load())
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the fixed-file confirmation report")
    else:
        OUTPUT.write_text(content)
    print(content.splitlines()[2])
