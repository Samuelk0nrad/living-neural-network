"""Audit a locked training choice against matched fresh fits, motor delays and goal changes."""

import argparse
import json
import re
from itertools import product
from pathlib import Path

from .. import control_results, motion_results
from .. import latency_results as paired
from . import density, learning, motion, scale, transfer_confirm, trust, volume


def _verify_visits(protocol, folder, case, init, archived):
    """Rebuild this run from its original per-start measurements without invoking a controller."""
    chunks = []
    for seed in protocol.seeds(init):
        path = folder / f"{case}-{init}-{seed}.json"
        chunk = json.loads(path.read_text())
        if not isinstance(chunk, dict) or set(chunk) != {*archived, "seed"}:
            raise ValueError(f"Unexpected confirmation fields in {path}")
        chunks.append(chunk)
    if transfer_confirm.join(protocol, case, init, chunks) != archived:
        raise ValueError(f"Cached visits differ from the archive for {case}, fit {init}")


def validate(raw, protocol, folder=None):
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(protocol.settings())).items()):
        raise ValueError("Unexpected confirmation protocol")
    rows = paired.indexed(raw, protocol=protocol)
    if folder is not None and transfer_confirm.training(protocol, folder) != raw["training"]:
        raise ValueError("Training files do not match report")
    hashes = {}
    datasets = set()
    datasets_by_init = {}
    same_data = (
        protocol.study == "width"
        or (protocol.study == "volume" and protocol.chosen.startswith("repeat-"))
        or (protocol.study == "density" and protocol.chosen.startswith("standard-"))
    )
    for (role, i), fit in zip(product((*protocol.gpu, "cpu"), protocol.INITS), raw["training"], strict=True):
        if (fit["role"], fit["init"]) != (role, i) or not re.fullmatch("[0-9a-f]{64}", fit["sha256"]):
            raise ValueError("Invalid training record or changed role")
        if role == "cpu":
            if (fit["case"], fit["updates"], fit["parameters"]) != ("cpu", motion.UPDATES, 4058):
                raise ValueError("Incorrect CPU reference")
        else:
            if protocol.study == "density" and role == "candidate":
                density.verify_row(fit, i, protocol.chosen)
            else:
                scale.verify_row(fit, i, protocol.gpu[role][1])
            if not re.fullmatch("[0-9a-f]{64}", fit["data"]):
                raise ValueError("Invalid training data")
            if protocol.study in learning.GRID:
                original = datasets_by_init.setdefault(i, fit.get("original_data", fit["data"]))
                learning.verify(fit, protocol.gpu[role][0], original)
            if protocol.study == "volume":
                variant, model, _ = protocol.gpu[role]
                key = variant + "-" + model
                volume.verify_row({**fit, "case": key}, i, key)
                if datasets_by_init.setdefault(i, fit["prefix"]) != fit["prefix"]:
                    raise ValueError("Changed the first eight blocks within a pair")
            if same_data and datasets_by_init.setdefault(i, fit["data"]) != fit["data"]:
                raise ValueError("Expected identical training examples within a pair")
            if not (same_data and role == "control"):
                if fit["data"] in datasets:
                    raise ValueError("Reused training data")
                datasets.add(fit["data"])
        hashes[role, i] = fit["sha256"]
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Reused a trained file")
    for (k, i), row in rows.items():
        key = "cpu" if k in trust.REFERENCE else k
        if row["sha256"] != hashes.get((key, i)) or tuple(row["recipe"]) != protocol.CASES[k]:
            raise ValueError("Unexpected recipe or weights in control visits")
        if k == "neutral" and set(row).intersection(("goals", "moving", "switches")):
            raise ValueError("Unexpected interventions for zero commands")
        if folder is not None:
            _verify_visits(protocol, folder, k, i, row)
    return rows


def decision(comparisons, failures, protocol):
    checks = {}
    for ref in protocol.PRIMARY[1:]:
        checks[ref] = paired.adoption(
            {"original": comparisons[ref]},
            {"original": failures[ref], "candidate": failures["candidate"]},
            "candidate",
            ("tanks", "tanks_after", "wheel"),
        )
    decision = {key: all(row[key] for row in checks.values()) for key in ("main", "delayed", "promote")}
    for key in ("losses", "increased"):
        decision[key] = list(dict.fromkeys(k for row in checks.values() for k in row[key]))
    return checks, decision


def model_label(protocol):
    return {
        "small-signed/adaptive": "Small signed model",
        "direction-attention": "Attention with changing motors",
        "repeat-large-attention": "Large attention with extra practice",
        "inverse-largest-signed": "Wide model with smaller steps",
    }.get(protocol.chosen, protocol.chosen.replace("-", " ").replace("/", " · ").capitalize())


def summarize(raw, protocol, folder=None):
    rows = validate(raw, protocol, folder)
    scores, failures, comparisons = paired.compare(
        rows, protocol, "candidate", protocol.settings()["resampling"], extra_metrics=control_results.after_swap
    )
    checks, outcome = decision(comparisons, failures, protocol)
    labels = {
        "candidate": model_label(protocol),
        **({"control": "Matched GPU control"} if "control" in protocol.gpu else {}),
        "fixed8": "Fixed 8",
        "adaptive": "Adaptive 8/16",
        "neutral": "Zero commands",
    }
    return {
        "labels": labels,
        "fits": len(protocol.INITS),
        "scores": scores,
        "failures": failures,
        "comparisons": comparisons,
        "decision": outcome,
        "checks": checks,
        "names": motion_results.NAMES,
    }


def report(summary, protocol):
    p = protocol
    result = summary["decision"]["promote"]
    labels = summary["labels"]
    refs = len(summary["checks"])
    parameters = density.PARAMETERS[p.chosen] if p.study == "density" else scale.dimensions(p.gpu["candidate"][1])[2]
    first = p.seeds(p.INITS[0]).start
    last = p.seeds(p.INITS[-1]).stop - 1
    design = "learning" if p.study in learning.GRID else p.study
    lines = [
        f"# Does the improvement hold after retraining? · {labels['candidate']}",
        "",
        "**Recommend the new training method.**" if result else "**The new method did not pass all transfer checks.**",
        f"Only the [development nominee]({p.study}.md), `{p.chosen}`,",
        f"entered this [confirmation]({design}-protocol.md). Each new model has",
        f"{parameters:,} weights. Training seeds {p.INITS[0]}–{p.INITS[-1]} and simulation",
        f"starts {first}–{last} were reserved for this test. Each fit controlled",
        "the same eight starts per body as its references. The CPU references",
        "share identical weights and differ only in reward history. Zero commands",
        "give a separate performance check. We selected no live file here.",
        "",
    ]
    if p.study == "width":
        lines += ["The matched GPU reference differs only in the size of the Adam steps.", ""]
    elif p.study == "twins":
        lines += [
            "The matched GPU reference sees exactly the same motion and original",
            "rewards, with a single label stream and the original loss.",
            "",
        ]
    elif p.study == "physics":
        lines += ["The matched GPU reference differs only in the simulated training data.", ""]
    elif p.study == "density":
        lines += [
            "The matched GPU reference uses the same movement model, the original",
            "sensor counts and the square-root normalization of the reward prior.",
            "",
        ]
    elif p.study == "volume":
        lines += [
            "The matched GPU reference uses the same model with batches of 256",
            "and eight passes through the first 32,768 generated lives.",
            "",
        ]
    lines += [
        "## Primary comparison",
        "",
        "Positive changes mean higher seven-body reward. Fits count the number",
        "of trained pairs that improved. A model must improve the mean and",
        f"win at least ten pairs at both timings against all {refs} references.",
        "Check each failure count and consistent losses separately. The intervals",
        f"use paired resampling of the twelve fits with seed {p.settings()['resampling']}.",
        "",
        "| Reference | Ordinary | Fits | 40 ms | Fits | More failures | Consistent losses | Pass |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for ref, check in summary["checks"].items():
        comp = summary["comparisons"][ref]

        def delta(name, comp=comp):
            r = comp[name]
            return f"{r['gain']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] | {r['positive']}/12"

        def names(key, check=check):
            return ", ".join(motion_results.NAMES[k] for k in check[key]) or "None"

        lines.append(
            f"| {labels[ref]} | {delta('main')} | {delta('delayed')} | {names('increased')} | {names('losses')} | {'Yes' if check['promote'] else 'No'} |"
        )
    lines += ["", *motion_results.tables(summary, p, "candidate", "Change the general training recipe")]
    lines += [
        "",
        f"[All visits](data/{p.name}.json) · [Evaluation](../../lab/continual/attention/transfer_confirm.py) ·",
        "[Analysis](../../lab/continual/attention/confirm_results.py) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=transfer_confirm.RESERVED)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--verify",
        type=Path,
        metavar="CACHE",
        help="Check cached weights, training records and every visit, then regenerate training example hashes.",
    )
    args = parser.parse_args()
    protocol = transfer_confirm.nominated(args.study)
    raw = json.loads(protocol.source.read_text())
    summary = summarize(raw, protocol, args.verify)
    if args.verify is not None:
        transfer_confirm.verify_examples(protocol, raw["training"])
    content = report(summary, protocol)
    path = trust.FOLDER / (protocol.name + ".md")
    if args.check:
        if path.read_text() != content:
            raise SystemExit("Regenerate the independent confirmation report")
    else:
        path.write_text(content)
    print(content.splitlines()[2])
