"""Identity checks and matched top-action comparisons for redundant readings."""

import argparse
import json
from itertools import product

import numpy as np

from .. import latency_selection, selection, transfer_results
from . import redundancy as study
from . import trust

OUTPUT = trust.FOLDER / "redundancy.md"


def arrays(raw):
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(study.settings())).items()):
        raise ValueError("Unexpected sensor audit")
    reference = study.reference()
    keys = [
        (i, b, d, j) for i, b, d in product(selection.INITS, study.BODIES, (0, 40)) for j in latency_selection.seeds(i)
    ]
    controls, changes = [], []
    for (i, b, d, j), r in zip(keys, raw["runs"], strict=True):
        if (r["init"], r["delay_ms"]) != (i, d) or reference[i, d, j, b] != (r["stats"], r["sha256"]):
            raise ValueError("Different driver or visit")
        for t, (a, rows) in zip(study.audit.CHECKS, r["cells"], strict=True):
            count = 19 + 2 * (t % 2)
            if a[0] != count or not all(
                type(v) is int and 0 <= v < count for v in (a[1], a[-1], *(r[0] for r in rows))
            ):
                raise ValueError("Invalid menu or selected index")
            controls.append(a)
            changes.append(rows)
    base = np.array(controls, dtype=float)
    changed = np.array(changes, dtype=float)
    n = len(keys) * len(study.audit.CHECKS)
    if base.shape != (n, len(study.CONTROL)) or changed.shape != (n, len(study.COPIES), len(study.METRICS)):
        raise ValueError("Missing or repeated condition")
    if any(not np.isfinite(a).all() or a.min() < 0 for a in (base, changed)):
        raise ValueError("Invalid diagnostic")
    if base[:, 3:5].max() > 2 + 1e-12 or changed[:, :, 2].max() > 2 + 1e-12:
        raise ValueError("Implausible reward gap")
    columns = dict(zip(study.CONTROL, base.T, strict=True))
    choices = {k: dict(zip(study.METRICS, changed[:, i, :].T, strict=True)) for i, k in enumerate(study.COPIES)}
    if any(np.any((c["chosen"] == columns["original"]) & (c["regret"] != columns["regret"])) for c in choices.values()):
        raise ValueError("Same real action must receive the same reward")
    for pos, k in enumerate(("init", "body", "delay", "seed")):
        columns[k] = np.repeat([key[pos] for key in keys], len(study.audit.CHECKS))
    columns["prefix"] = np.tile(study.audit.CHECKS, len(keys))
    return columns, choices


def compare(original, changed, **where):
    mask = np.ones(len(original["regret"]), dtype=bool)
    for k, v in where.items():
        mask &= original[k] == v
    different = original["original"] != changed["chosen"]
    strict = mask & (np.minimum(original["margin"], changed["margin"]) > study.TIE)
    before = original["regret"][mask]
    after = changed["regret"][mask]
    return {
        "n": int(mask.sum()),
        "strict": int(strict.sum()),
        "changed": int(different[mask].sum()),
        "top": int(different[strict].sum()),
        "before": float(before.mean()),
        "after": float(after.mean()),
        "better": int((after < before).sum()),
        "worse": int((after > before).sum()),
        "random": float(original["random"][mask].mean()),
    }


def report(raw):
    base, choices = arrays(raw)
    total = compare(base, choices[4])
    priority = total["strict"] > 0 and 10 * total["top"] >= total["strict"]
    permutes = np.count_nonzero(base["chosen"] != base["original"])
    lines = [
        "# Can a copy of a sensor change the command?",
        "",
        f"**Four identical copies changed {total['top']} of {total['strict']} decisions outside ties.**",
        "This meets the [predeclared threshold](redundancy-protocol.md) for a training test."
        if priority
        else "This falls below the [predeclared threshold](redundancy-protocol.md) for a training test.",
        "All 336 original visits reproduced the measured rewards and failures exactly.",
        "No physical state, command, objective or noise source changed. These are",
        "decisions from the original controller's history. The copies never",
        "controlled the next state.",
        "",
        "## Did the number of copies matter?",
        "",
        "Each row repeats the entire sensor vector throughout each of 1,344 histories.",
        "Original and copied scores come from the same two-step menu. A change",
        "outside ties requires both top-two gaps to exceed 0.00000001. Regret is",
        "the mean reward lost against the best measured action on that menu.",
        "Lower regret is better. The last two columns count strictly better and",
        "worse measured outcomes, including ties in the model's forecasts.",
        "",
        "| Copies | Changed | Outside ties | Original regret | Copied regret | Random regret | Better | Worse |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def row(title, r):
        return f"| {title} | {r['changed']}/{r['n']} | {r['top']}/{r['strict']} | {r['before']:.6f} | {r['after']:.6f} | {r['random']:.6f} | {r['better']} | {r['worse']} |"

    for k, v in choices.items():
        lines.append(row(k, compare(base, v)))
    lines.extend(
        [
            "",
            "## Is the reward prior responsible?",
            "",
            f"Reversing the wire order changed {permutes} commands. The largest",
            f"change in a predicted reading was {base['movement'].max():.2g} and",
            f"the largest score deviation was {base['score'].max():.2g}.",
            "Repeating the evidence changes one part of the mathematical model.",
            "The [initial reward prediction](channel-density.md) sums features",
            "and divides by the square root of the sensor count. With k copies",
            "that term grows by √k. The temporary adjustment then sees a different",
            "initial prediction and must itself be fitted again.",
            "",
            "On the original inputs, multiply just the prior output vector by √k.",
            "The reproduction column checks agreement with copied evidence.",
            "On the copied inputs, divide the same vector by √k and compare with",
            "the original controller. Each number is the largest absolute difference",
            "over all menus and both predicted endpoints.",
            "",
            "| Copies | Sensor forecast | Score | Reproduction error | Restoration error |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, v in choices.items():
        lines.append(
            "| "
            + str(k)
            + " | "
            + " | ".join(f"{v[key].max():.3g}" for key in ("movement", "gap", "scaled", "restored"))
            + " |"
        )
    for group, labels in (
        ("body", {b: transfer_results.NAMES[b] for b in study.BODIES}),
        ("delay", {0: "Ordinary", 40: "40 ms delay"}),
        ("prefix", {k: str(k) + " real commands" for k in study.audit.CHECKS}),
        ("init", {i: f"Fit {i}" for i in selection.INITS}),
    ):
        lines += [
            "",
            f"## Four copies by { {'body': 'body', 'delay': 'timing', 'prefix': 'history', 'init': 'training seed'}[group] }",
            "",
            "| Setting | Changed | Outside ties | Original regret | Copied regret | Random regret | Better | Worse |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines.extend(row(label, compare(base, choices[4], **{group: key})) for key, label in labels.items())
    lines += [
        "",
        "## What this tells us",
        "",
        "An exact digital copy carries no new evidence. Real sensors can carry",
        "independent information. This test cannot tell us whether the quadcopter",
        "would fly better with fewer sensors or how a changed reward prior would",
        "affect a whole visit. A command that wins over 160 ms can still lose",
        "over 20 seconds.",
        "",
        "These six Adaptive 8/16 files use the same [development starts](memory.md)",
        "as earlier. Each row of `cells` corresponds to one time in `checks`.",
        "It contains the `control` fields followed by one array in `fields` order",
        "for each requested copy count. Choice numbers index the same menu.",
        "",
        "[Saved decisions](data/redundancy.json) · [Code](../../lab/continual/attention/redundancy.py) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report(json.loads(study.SOURCE.read_text()))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the redundancy report")
    else:
        OUTPUT.write_text(content)
    print(content.splitlines()[2])
