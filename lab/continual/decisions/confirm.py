"""One independent test with a control for the label distribution and another for the loss."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from ..attention import confirm_results, motion, physics_study, scale, transfer_confirm
from . import data, selection, study

SOURCE = study.FOLDER / "data/fresh.json"


@dataclass(frozen=True)
class Protocol(transfer_confirm.Protocol):
    eligible: bool
    allocation = (800, 110000, 8118)
    shared_examples = ("candidate", "zero")

    def __post_init__(self):
        if self.study != "menus" or self.chosen not in selection.CONTENDERS or type(self.eligible) is not bool:
            raise ValueError("Expected a complete menu training proposal")

    @property
    def gpu(self):
        method, model = study.CASES[self.chosen]
        return {
            "candidate": (method, model, "adaptive"),
            "control": ("original", model, "adaptive"),
            "zero": ("zero", model, "adaptive"),
        }

    @property
    def name(self):
        return "fresh"

    @property
    def source(self):
        return SOURCE

    def settings(self):
        return {
            **super().settings(),
            "screen_passed": self.eligible,
            "temperature": data.TEMPERATURE,
            "pair_batch": data.PAIR_BATCH,
            "menu_batch": data.MENU_BATCH,
            "menu_size": data.WIDTH,
        }


def nominated(path=study.SOURCE):
    return Protocol("menus", *selection.nominated(path))


def gpu_fit(protocol, folder, resume):
    study.gpu()
    for i in protocol.INITS:
        examples, digest = data.prepare(i)
        schedule = data.schedule(i)
        for role in protocol.shared_examples:
            variant, model, _ = protocol.gpu[role]
            study.fit(folder / role, f"{variant}-{model}", i, examples, schedule, digest, resume)
        del examples
        model = protocol.gpu["control"][1]
        path = motion.checkpoint(folder / "control", model, i)
        if resume and path.with_suffix(".json").exists():
            physics_study.read_fit(path, i, model)
        else:
            scale.fit(i, model, folder / "control", *scale.prepare(i))


def verify_examples(protocol, training):
    by_role = {(r["init"], r["role"]): r["data"] for r in training if r["role"] != "cpu"}
    for i in protocol.INITS:
        expected = data.prepare(i)[1]
        if any(by_role[i, k] != expected for k in protocol.shared_examples):
            raise ValueError("Incorrect menu examples")
        if by_role[i, "control"] != scale.prepare(i)[1][8]:
            raise ValueError("Different conventional examples")


def summarize(raw, protocol, folder=None):
    if any(
        (
            row.get("method") != protocol.gpu[row["role"]][0]
            if row["role"] in protocol.shared_examples
            else "method" in row
        )
        for row in raw["training"]
    ):
        raise ValueError("Different objective in the fresh test")
    summary = confirm_results.summarize(raw, protocol, folder)
    method, model = study.CASES[protocol.chosen]
    summary["labels"] = {
        "candidate": study.NAMES[method] + ", " + model.replace("-", " "),
        "control": "Original training",
        "zero": "Same menus vs zero",
        "fixed8": "Fixed 8 (CPU)",
        "adaptive": "Adaptive 8/16 (CPU)",
        "neutral": "No drive",
    }
    summary["decision"]["promote"] &= protocol.eligible
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("gpu", "cpu", "evaluate"))
    parser.add_argument("--folder", type=Path, default=study.CACHE / "fresh")
    parser.add_argument("--output", type=Path, default=study.CACHE / "fresh.json")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    protocol = nominated()
    args.folder.mkdir(exist_ok=True, parents=True)
    print(protocol.chosen, "eligible" if protocol.eligible else "exploratory", flush=True)
    if args.phase == "gpu":
        gpu_fit(protocol, args.folder, args.resume)
    elif args.phase == "cpu":
        transfer_confirm.execute(transfer_confirm.cpu_fit, {i: (args.folder, i) for i in protocol.INITS}, args.jobs)
    else:
        transfer_confirm.evaluate(protocol, args.folder, args.jobs, args.output, args.resume)
        summary = summarize(json.loads(args.output.read_text()), protocol, args.folder)
        print(summary["decision"])
