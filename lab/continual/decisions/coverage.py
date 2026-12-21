"""Spend the same number of forecasts on more states, and isolate the cost of the extra simulation."""

import argparse
import json
import re
from itertools import product
from pathlib import Path

import numpy as np

from .. import control_results, motion_results
from .. import latency_results as paired
from ..attention import confirm_results, motion, scale, scale_choice
from ..attention.scale_choice import table
from . import additional, audit, audit_results, confirm, data, selection, stages, study

SOURCE = study.FOLDER / "data/coverage.json"
AUDIT = SOURCE.with_name("coverage-decisions.json")
ALLOCATION = {"seven": "seven", "sevenzero": "seven", "expanded": "expanded", "expandedzero": "expanded"}
LABELS = {
    "seven": "7 commands",
    "sevenzero": "7 vs zero",
    "expanded": "21, more states",
    "expandedzero": "21 vs zero, more states",
    "candidate": "21 commands",
    "zero": "21 vs zero",
    "control": "Original training",
    "fixed8": "Fixed 8 (CPU)",
    "adaptive": "Adaptive 8/16 (CPU)",
    "neutral": "No drive",
}


class Protocol(confirm.Protocol):
    observers = ("original", "candidate", "zero", *ALLOCATION)

    @property
    def original(self):
        return confirm.Protocol(self.study, self.chosen, self.eligible)

    def loss(self, role):
        return "zero" if role.endswith("zero") else study.CASES[self.chosen][0]

    @property
    def gpu(self):
        model = study.CASES[self.chosen][1]
        return {
            **super().gpu,
            **{role: (size + "-" + self.loss(role), model, "adaptive") for role, size in ALLOCATION.items()},
        }

    def settings(self):
        return {
            **super().settings(),
            "study": "coverage",
            "allocations": data.ALLOCATIONS,
            "roles": ALLOCATION,
            "menu_size": {k: w for k, (w, n) in data.ALLOCATIONS.items()},
            "menu_batch": {k: data.MENU_BATCH * data.WIDTH // w for k, (w, n) in data.ALLOCATIONS.items()},
        }


def nominated():
    return Protocol("menus", *selection.nominated())


def metadata(p, role, digest):
    return {"method": p.loss(role), "allocation": ALLOCATION[role], "schedule": digest}


def train(p, folder, resume):
    from .loss import Trainer

    study.gpu()
    model = p.gpu["candidate"][1]
    for init, size in product(p.INITS, ("seven", "expanded")):
        examples, digest = data.prepare(init, allocation=size)
        plan = data.schedule(init, allocation=size)
        for role in (size, size + "zero"):
            target = motion.checkpoint(folder / role, model, init)
            meta = metadata(p, role, stages.fingerprint(plan))
            print(f"{role} {init} ({p.loss(role)})", flush=True)
            if resume and target.with_suffix(".json").exists():
                row = json.loads(target.with_suffix(".json").read_text())
            else:
                row = scale.train_scheduled(
                    init,
                    model,
                    target.parent,
                    examples,
                    plan,
                    digest,
                    lambda net, name=meta["method"], alloc=size: Trainer(net, name, allocation=alloc),
                    meta,
                )
            scale.verify_row(row, init, model, target)
            if row["data"] != digest or any(row.get(k) != v for k, v in meta.items()):
                raise ValueError("Different allocation, method or training examples")
        del examples


def training(p, folder):
    rows = []
    model = p.gpu["candidate"][1]
    for role, init in product(ALLOCATION, p.INITS):
        path = motion.checkpoint(folder / role, model, init)
        fit = json.loads(path.with_suffix(".json").read_text())
        timing = json.loads(path.with_suffix(".times.json").read_text())
        scale.verify_row(fit, init, model, path)
        scale.load(path, model, "adaptive")
        rows.append({"role": role, "time": timing, **fit})
    return rows


def validate(raw, original, p, folder=None):
    if any(raw.get(k) != v for k, v in json.loads(json.dumps(p.settings())).items()):
        raise ValueError("Unexpected coverage settings")
    if folder is not None and training(p, folder) != raw["training"]:
        raise ValueError("Assessment does not match local coverage files")
    seen = {r["sha256"] for r in original["training"]}
    examples = {r["data"] for r in original["training"] if "data" in r}
    scale_choice.costs(raw, [r["time"] for r in raw["training"]])
    identities = {}
    for (role, i), fit, row in zip(product(ALLOCATION, p.INITS), raw["training"], raw["runs"], strict=True):
        model = p.gpu[role][1]
        scale.verify_row(fit, i, model)
        size = ALLOCATION[role]
        if (size, i) not in identities:
            digest = fit["data"]
            if not re.fullmatch("[0-9a-f]{64}", digest) or digest in examples:
                raise ValueError("Reused or invalid training examples")
            if folder is not None and data.prepare(i, allocation=size)[1] != digest:
                raise ValueError("Different regenerated training examples")
            examples.add(digest)
            identities[size, i] = (digest, stages.fingerprint(data.schedule(i, allocation=size)))
        digest, plan = identities[size, i]
        if (
            fit["role"] != role
            or fit["sha256"] in seen
            or not re.fullmatch("[0-9a-f]{64}", fit["sha256"])
            or fit["data"] != digest
            or any(fit.get(k) != v for k, v in metadata(p, role, plan).items())
            or (row["case"], row["init"], tuple(row["recipe"]), row["sha256"])
            != (role, i, p.CASES[role], fit["sha256"])
        ):
            raise ValueError("Mismatched data, schedule, objective, weights or test visits")
        seen.add(fit["sha256"])
        if folder is not None:
            confirm_results._verify_visits(p, folder, role, i, row)
    return paired.indexed({**raw, "runs": [*original["runs"], *raw["runs"]]}, protocol=p)


def compare(raw, original, p, folder=None):
    confirm.summarize(original, p.original, folder)
    indexed = validate(raw, original, p, folder)
    comparisons, checks = {}, {}
    for key in ("seven", "expanded"):
        scores, failures, rows = paired.compare(
            indexed, p, key, p.settings()["resampling"], extra_metrics=control_results.after_swap
        )
        comparisons[key] = rows
        checks[key] = {
            ref: paired.adoption(
                {"original": rows[ref]},
                {"original": failures[ref], key: failures[key]},
                key,
                ("tanks", "tanks_after", "wheel"),
            )
            for ref in p.PRIMARY
            if ref != key
        }
    return scores, failures, comparisons, checks


def report(summary, obs, p):
    scores, failures, comparisons, checks = summary
    method, model = study.CASES[p.chosen]
    lines = [
        "# More choices or more situations?",
        "",
        "**Seven passed against 21 at equal simulation cost.**"
        if checks["seven"]["candidate"]["promote"]
        else "**Seven did not pass against 21 at equal simulation cost.**",
        f"All new models use {study.NAMES[method]} or the matched Zero control",
        f"on {model.replace('-', ' ')}. The [coverage test](coverage-protocol.md)",
        "reuses the [fresh study](fresh.md) and its twelve paired seeds",
        "for training. Each trained model faces eight new starts per body.",
        "",
        "With seven commands, the same simulator budget covers more states.",
        "The second test keeps 21 commands per state and uses 62.5% more",
        "simulation. Both retain all 130 paired examples and 252 other",
        "forecasts per update. All still choose between 19 or 21 commands.",
        "",
        "## Changes in whole visits",
        "",
        "The primary comparison is the first row. Other rows are descriptive.",
        "Counts are positive training pairs out of twelve. Failure changes",
        "count planar crashes, cart falls and quad crashes under ordinary timing.",
        "",
        table("Training", "Reference", "Ordinary", "Fits ahead", "40 ms", "Fits ahead", "Extra failures", "Pass"),
        table("---", "---", "---:", "---:", "---:", "---:", "---", "---"),
    ]
    for key in ("seven", "expanded"):
        for ref in ("candidate", key + "zero", "control", "adaptive", "fixed8"):
            a, b = (comparisons[key][ref][k] for k in ("main", "delayed"))
            extra = [failures[key][k] - failures[ref][k] for k in ("raw_drone", "cartpole", "quad")]
            lines.append(
                table(
                    LABELS[key],
                    LABELS[ref],
                    f"{a['gain']:+.5f}",
                    a["positive"],
                    f"{b['gain']:+.5f}",
                    b["positive"],
                    scale_choice.counts(extra),
                    "Yes" if checks[key][ref]["promote"] else "No",
                )
            )
    lines += [
        "",
        "## Decisions on the original histories",
        "",
        "The 10,752 choices, underlying outcomes and the three shared",
        "observers match the [fresh audit](fresh-decisions.md). Reward missed",
        "is the gap to the best command. Lower is better. The change and",
        "lower fit counts compare each observer with the original 21-command",
        "training allocation using the selected loss.",
        "",
        table("Observer", "Reward missed", "Change", "95% interval", "Lower fits", "Best chosen", "Reward gap error"),
        table("---", *(["---:"] * 6)),
    ]
    for name in p.observers:
        d = audit_results.interval(obs, name, "candidate")
        v = {k: audit_results.by_fit(obs, k, name).mean() for k in ("menu_regret", "best_rate", "reward_mse")}
        lines.append(
            table(
                LABELS["control" if name == "original" else name],
                f"{v['menu_regret']:.6f}",
                f"{d['gain']:+.6f}",
                f"[{d['low']:+.6f}, {d['high']:+.6f}]",
                d["wins"],
                f"{v['best_rate']:.2%}",
                f"{np.sqrt(v['reward_mse']):.6f}",
            )
        )
    for key in ("seven", "expanded"):
        filtered = {ref: comparisons[key][ref] for ref in ("candidate", key + "zero")}
        block = {
            "scores": scores,
            "failures": failures,
            "labels": LABELS,
            "comparisons": filtered,
            "decision": checks[key]["candidate"],
        }
        lines += [
            "",
            f"## {LABELS[key]} against the original allocation",
            "",
            *[
                line.replace("## ", "### ", 1) if line.startswith("## ") else line
                for line in motion_results.tables(block, p, key, "Pass against the original 21-command allocation")
            ],
        ]
    lines += [
        "",
        "[Additional visits](data/coverage.json) · [Decision measurements](data/coverage-decisions.json) · [Reproduction](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gpu", "evaluate", "audit", "report"))
    parser.add_argument("--folder", type=Path, default=stages.FOLDER)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    protocol = nominated()
    if args.phase == "gpu":
        train(protocol, args.folder, args.resume)
    elif args.phase == "evaluate":
        additional.evaluate(
            protocol,
            args.folder,
            args.jobs,
            args.output or study.CACHE / "coverage.json",
            args.resume,
            ALLOCATION,
            training(protocol, args.folder),
        )
    elif args.phase == "audit":
        audit.run(
            "coverage",
            args.jobs,
            args.folder,
            None,
            args.resume,
            False,
            args.output or study.CACHE / "coverage-decisions.json",
            protocol,
        )
    else:
        raw, original, records, baseline = (
            json.loads(f.read_text()) for f in (SOURCE, confirm.SOURCE, AUDIT, audit.SOURCES["fresh"])
        )
        summary = compare(raw, original, protocol, args.verify)
        obs = additional.observations("coverage", raw, original, protocol, records, baseline, args.verify)
        content = report(summary, obs, protocol)
        dest = study.FOLDER / "coverage.md"
        if args.check:
            if dest.read_text() != content:
                raise SystemExit("Regenerate " + dest.name)
        else:
            dest.write_text(content)
        print(content.splitlines()[2])
