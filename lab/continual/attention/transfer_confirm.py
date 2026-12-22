"""Confirm a preselected GPU recipe on new fits and new simulator starts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from ...worlds.base import DT
from .. import (
    control_check,
    demo,
    file_trials,
    history_check,
    latency_training,
    motion_check,
    motor_switch,
    ring,
)
from ..command_interval import DURATION
from . import density, density_data, learning, motion, physics_study, scale, trust

# First training seed, first start, paired resampling seed.
RESERVED = {
    "scale": (660, 92000, 7312),
    "physics": (680, 96000, 7316),
    "volume": (700, 98000, 7319),
    "density": (720, 100000, 7322),
    "width": (740, 102000, 7325),
    "twins": (760, 104000, 7328),
}


@dataclass(frozen=True)
class Protocol:
    study: str
    chosen: str
    LIVES = history_check.LIVES
    BODIES = history_check.BODIES
    DELAYS = history_check.DELAYS

    def __post_init__(self):
        if self.study not in RESERVED:
            raise ValueError("Unknown confirmation study")
        if self.study == "scale":
            if self.chosen not in scale.COMBINATIONS or self.chosen in scale.ANCHORS:
                raise ValueError("Invalid scale nominee")
        elif self.study in learning.GRID:
            if self.chosen not in learning.MATCHES[self.study]:
                raise ValueError("Invalid training intervention")
        elif self.study == "density":
            if self.chosen not in density.CASES or density.baseline(self.chosen):
                raise ValueError("Invalid sensor density nominee")
        elif self.study == "volume":
            variant, _, model = self.chosen.partition("-")
            if (
                variant not in ("repeat", "expand")
                or model not in scale.CASES
                or scale.CASES[model][0] not in ("small", "large")
            ):
                raise ValueError("Invalid volume nominee")
        elif self.chosen not in physics_study.CASES or self.chosen.startswith("unchanged-"):
            raise ValueError("Invalid physics nominee")

    @property
    def allocation(self):
        return RESERVED[self.study]

    @property
    def shared_examples(self):
        if (
            self.study == "width"
            or (self.study == "volume" and self.chosen.startswith("repeat-"))
            or (self.study == "density" and self.chosen.startswith("standard-"))
        ):
            return ("candidate", "control")
        return ()

    @property
    def INITS(self):
        low = self.allocation[0]
        return tuple(range(low, low + 12))

    @property
    def gpu(self):
        if self.study in learning.GRID:
            variant, model = learning.CASES[self.study][self.chosen]
            return {"candidate": (variant, model, "adaptive"), "control": ("base", model, "adaptive")}
        if self.study == "scale":
            model, rule = scale.COMBINATIONS[self.chosen]
            return {"candidate": ("unchanged", model, rule)}
        if self.study == "density":
            layout, _, mode = density.CASES[self.chosen]
            return {
                "candidate": (layout, self.chosen, "adaptive"),
                "control": ("unchanged", "small-" + mode, "adaptive"),
            }
        if self.study == "volume":
            condition, model = self.chosen.split("-", 1)
            return {"candidate": (condition, model, "adaptive"), "control": ("base", model, "adaptive")}
        condition, model = physics_study.CASES[self.chosen]
        return {"candidate": (condition, model, "adaptive"), "control": ("unchanged", model, "adaptive")}

    @property
    def PRIMARY(self):
        return (*self.gpu, *trust.REFERENCE)

    @property
    def CASES(self):
        return {
            **{
                name: (variant + "/" + model, 4, rule, "radius-square")
                for name, (variant, model, rule) in self.gpu.items()
            },
            "fixed8": history_check.CASES["original"],
            "adaptive": history_check.CASES["adaptive"],
            "neutral": history_check.CASES["neutral"],
        }

    def seeds(self, init):
        if init not in self.INITS:
            raise ValueError("Use the designated training seeds")
        first = self.allocation[1] + self.INITS.index(init) * self.LIVES
        return range(first, first + self.LIVES)

    def conditions(self, case):
        return tuple(self.DELAYS) if case in self.PRIMARY else ("trials",)

    @property
    def name(self):
        return f"{self.study}-confirm"

    @property
    def source(self):
        return trust.FOLDER / "data" / (self.name + ".json")

    def settings(self):
        return {
            "study": self.study,
            "chosen": self.chosen,
            "inits": self.INITS,
            "bodies": self.BODIES,
            "delays": self.DELAYS,
            "lives": self.LIVES,
            "cases": self.CASES,
            "families": ring.FAMILIES,
            "switch_bodies": motor_switch.BODIES,
            "dt": DT,
            "duration": DURATION,
            "resampling": self.allocation[2],
            "gpu": self.gpu,
        }


def nominated(study):
    if study == "scale":
        from . import scale_choice

        choice = scale_choice.summarize(json.loads(scale.SOURCE.read_text()))[-1]
    elif study == "physics":
        from . import physics_choice

        choice = physics_choice.summarize(json.loads(physics_study.SOURCE.read_text()))[-1]
    elif study == "volume":
        from . import volume, volume_choice

        choice = volume_choice.summarize(json.loads(volume.SOURCE.read_text()))[-1]
    elif study == "density":
        from . import density_choice

        choice = density_choice.summarize(json.loads(density.SOURCE.read_text()))[-1]
    elif study in learning.GRID:
        from . import learning_choice

        choice = learning_choice.summarize(json.loads(learning.SOURCES[study].read_text()), study)[-1]
    else:
        raise ValueError("Unknown study")
    if choice is None:
        raise ValueError("No development nominee, do not open confirmation starts")
    return Protocol(study, choice)


def path_for(protocol, folder, init, case):
    if case in trust.REFERENCE or case == "cpu":
        return folder / f"cpu-{init}.npz"
    variant, model, _ = protocol.gpu[case]
    return motion.checkpoint(folder / (variant if protocol.study == "volume" else case), model, init)


def cpu_fit(folder, init):
    net, updates = latency_training.fit(init, "ends", ticks=4)
    if updates != motion.UPDATES or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Changed the reference training process")
    path = folder / f"cpu-{init}.npz"
    demo.save(net, path)
    scale.save_json(
        path.with_suffix(".json"),
        {"init": init, "case": "cpu", "updates": updates, "parameters": 4058, "sha256": file_trials.fingerprint(path)},
    )


def gpu_fit(protocol, folder):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Need a CUDA device")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for init in protocol.INITS:
        if protocol.study in learning.GRID:
            variant, model, _ = protocol.gpu["candidate"]
            data, hashes = learning.prepare(init, learning.source(variant))
            scale.fit(init, model, folder / "candidate", data, hashes, **learning.options(variant))
            original = [row[:3] for row in data]
            scale.fit(init, model, folder / "control", original, {8: hashes.get("original", hashes[8])})
            del original, data
            continue
        if protocol.study == "volume":
            from . import volume

            data, hashes = volume.prepare(init, blocks=64 if protocol.chosen.startswith("expand-") else 8)
            for variant, model, _ in protocol.gpu.values():
                volume.fit(init, f"{variant}-{model}", folder, data, hashes)
            del data
            continue
        for case, (variant, model, _) in protocol.gpu.items():
            if protocol.study == "density" and case == "candidate":
                data, hashes = density_data.prepare(init, variant)
                density.fit(init, model, folder / case, data, hashes)
                del data
                continue
            data, hashes = scale.prepare(init) if variant == "unchanged" else physics_study.prepare(init, variant)
            scale.fit(init, model, folder / case, data, hashes)
            del data


def training(protocol, folder):
    rows = []
    for case, init in product((*protocol.gpu, "cpu"), protocol.INITS):
        path = path_for(protocol, folder, init, case)
        record = json.loads(path.with_suffix(".json").read_text())
        if protocol.study == "density" and case == "candidate":
            density.verify_row(record, init, protocol.chosen, path)
        elif case in protocol.gpu:
            scale.verify_row(record, init, protocol.gpu[case][1], path)
        elif record["sha256"] != file_trials.fingerprint(path) or (record["case"], record["init"]) != (case, init):
            raise ValueError("Different CPU weights")
        rows.append({"role": case, **record})
    return rows


def verify_examples(protocol, training):
    """Rebuild the pre-cast GPU examples, including any unmodified matched control."""
    records = {(r["role"], r["init"]): r for r in training}
    variant, model, _ = protocol.gpu["candidate"]
    for init in protocol.INITS:
        original = scale.prepare(init)[1]
        expected = original[8]
        if protocol.study == "scale":
            expected = original[scale.REGIMES[scale.CASES[model][0]][0]]
        elif protocol.study == "physics":
            expected = physics_study.prepare(init, variant)[1][8]
        elif protocol.study == "density":
            expected = density_data.prepare(init, variant)[1][8]
        elif protocol.study == "twins":
            hashes = learning.prepare(init, learning.source(variant))[1]
            if hashes["original"] != original[8]:
                raise ValueError(f"Different underlying examples for paired goals at {init}")
            expected = hashes[8]
        elif protocol.study == "volume" and variant == "expand":
            from . import volume

            hashes = volume.prepare(init)[1]
            if hashes[8] != original[8]:
                raise ValueError(f"Volume prefix differs from the original examples at {init}")
            expected = hashes[64]
        if records["candidate", init]["data"] != expected:
            raise ValueError(f"Different candidate examples at {init}")
        if "control" in protocol.gpu and records["control", init]["data"] != original[8]:
            raise ValueError(f"Different control examples at {init}")


def controller(protocol, folder, init, case):
    if case == "neutral":
        return None, None
    path = path_for(protocol, folder, init, case)
    if case in trust.REFERENCE:
        net = trust.configure(demo.load(path, centered=True), case)
        for w in net.weights:
            w.setflags(write=False)
    elif protocol.study == "density" and case == "candidate":
        net = density.load(path, protocol.chosen)
    else:
        _, model, rule = protocol.gpu[case]
        net = scale.load(path, model, rule)
    return net, file_trials.fingerprint(path)


def assess(protocol, folder, case, init, seed, resume, *, loader=None):
    if seed not in protocol.seeds(init):
        raise ValueError("Unexpected simulator start")
    net, digest = (loader or controller)(protocol, folder, init, case)
    recipe = protocol.CASES[case]
    path = folder / f"{case}-{init}-{seed}.json"
    if resume and path.exists():
        row = json.loads(path.read_text())
        if (row["sha256"], row["case"], row["init"], tuple(row["recipe"]), row["seed"]) != (
            digest,
            case,
            init,
            recipe,
            seed,
        ):
            raise ValueError("Changed weights or setting for a completed start")
        return row
    row = control_check.assess_model(
        init,
        case,
        recipe,
        [seed],
        protocol.conditions(case),
        protocol.BODIES,
        motion_check.body,
        net,
        interventions=case in protocol.PRIMARY,
    )
    row.update(sha256=digest, seed=seed)
    scale.save_json(path, row)
    return row


def join(protocol, case, init, chunks):
    seeds = list(protocol.seeds(init))
    if [r["seed"] for r in chunks] != seeds or any(
        (r["case"], r["init"], tuple(r["recipe"]), r["sha256"])
        != (case, init, protocol.CASES[case], chunks[0]["sha256"])
        for r in chunks
    ):
        raise ValueError("Missing or reordered starts, weights or recipes")
    row = {k: chunks[0][k] for k in ("case", "init", "recipe", "sha256")}
    fields = list(protocol.conditions(case))
    if case in protocol.PRIMARY:
        fields.extend(("goals", "switches", "moving"))
    # The existing checks expect each body (or goal) followed by its eight starts.
    for field in fields:
        row[field] = [visit for block in zip(*(r[field] for r in chunks), strict=True) for visit in block]
    return row


def execute(worker, jobs, count):
    if count < 1:
        raise ValueError("Request at least one CPU worker")
    rows = {}
    with ProcessPoolExecutor(max_workers=count) as pool:
        futures = {pool.submit(worker, *args): key for key, args in jobs.items()}
        for n, f in enumerate(as_completed(futures), 1):
            key = futures[f]
            rows[key] = f.result()
            print(f"{n}/{len(futures)} {key}", flush=True)
    return rows


def evaluate(protocol, folder, jobs, output, resume):
    fits = training(protocol, folder)
    pairs = list(product(protocol.CASES, protocol.INITS))
    work = {(k, i, j): (protocol, folder, k, i, j, resume) for k, i in pairs for j in protocol.seeds(i)}
    records = execute(assess, work, jobs)
    runs = [join(protocol, k, i, [records[k, i, j] for j in protocol.seeds(i)]) for k, i in pairs]
    raw = {"numpy": np.__version__, **protocol.settings(), "training": fits, "runs": runs}
    output.parent.mkdir(exist_ok=True, parents=True)
    scale.save_json(output, raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=RESERVED)
    parser.add_argument("phase", choices=("gpu", "cpu", "evaluate"))
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Resume interrupted assessments")
    args = parser.parse_args()
    protocol = nominated(args.study)
    folder = args.folder or trust.CACHE / protocol.name
    folder.mkdir(exist_ok=True, parents=True)
    print(protocol.study, protocol.chosen, flush=True)
    if args.phase == "gpu":
        gpu_fit(protocol, folder)
    elif args.phase == "cpu":
        execute(cpu_fit, {i: (folder, i) for i in protocol.INITS}, args.jobs)
    else:
        evaluate(protocol, folder, args.jobs, args.output or trust.CACHE / (protocol.name + ".json"), args.resume)
