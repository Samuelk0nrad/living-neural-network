"""Run paired displacement and adaptation diagnostics on public local-study checkpoints."""

import argparse
import gzip
import json
from pathlib import Path

import torch

from . import local_study, pulse, pulse_displacement, pulse_shift, train

DISPLACEMENT = (local_study.LINKS, local_study.FLIGHT, pulse.Shape("thrust", 14, 4))
SHIFTS = local_study.VALIDATION[:4]


def measure(folder, kind, *, seed, batch=16, batches=6, parent=None, stage="control", horizon=1):
    """Match histories across all runs. Sensor identities are available only to the scorer."""
    if kind not in {"displacement", "shift"} or stage not in {"physics", "control"}:
        raise ValueError("Unknown measure or training endpoint")
    if seed < 0 or batch < 2 or not 1 <= batches <= 100:
        raise ValueError("Expected distinct lives and disjoint body seed blocks")
    if kind == "shift" and (batches != 1 or horizon != 1):
        raise ValueError("Shift outcomes are collected in a single batch per body at the native step")
    folder = Path(folder)
    net, cfg = local_study.load(folder, stage, "cpu")
    manifest = json.loads((folder / "manifest.json").read_text())
    lessons = cfg.lessons
    if parent is not None and cfg.held_ticks:
        raise ValueError("Score a fixed parent separately from duration-conditioned forecasts")
    sources = {x.name: manifest["files"][f"{stage}-{x.name}.npz"] for x in lessons}
    if parent is not None:
        if manifest["parent"] is None or any(x.name == "parent" for x in lessons):
            raise ValueError("Expected a distinct shared parent")
        model, origin = train._initialize(cfg.recipe(), Path(parent), "cpu")
        if origin != manifest["parent"]:
            raise ValueError("The parent does not match the recorded initialization")
        net = pulse.Packed([net.unpack(i) for i in range(len(lessons))] + [model])
        lessons = (*lessons, pulse.Lesson("parent"))
        sources["parent"] = origin["sha256"]
    result = {
        "name": folder.name,
        "manifest_sha256": local_study.digest(folder / "manifest.json"),
        "weights": sources,
        "kind": kind,
        "stage": stage,
        "options": {"seed": seed, "batch": batch, "batches": batches},
    }
    if kind == "displacement":
        result["results"] = {
            shape.family: pulse_displacement.evaluate(
                net,
                lessons,
                fit=cfg.seed,
                shape=shape,
                seed=seed + 100 * i,
                batch=batch,
                batches=batches,
                horizon=horizon,
                query_ticks=horizon if cfg.held_ticks else 1,
            )
            for i, shape in enumerate(DISPLACEMENT)
        }
    else:
        result["results"] = pulse_shift.evaluate(net, lessons, shapes=SHIFTS, seed=seed, batch=batch)
    return result


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def save(path, data, *, replay=False):
    """Match the full JSON payload, including every start and all provenance."""
    body = encode(data)
    if replay:
        if gzip.decompress(path.read_bytes()) != body:
            raise ValueError(f"Different replay for {path.name}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as out:
            out.write(gzip.compress(body, compresslevel=6, mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("displacement", "shift"))
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--batches", type=int)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--stage", choices=("physics", "control"), default="control")
    parser.add_argument("--parents", type=Path, nargs="+")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    parents = args.parents or [None] * len(args.folders)
    if len(parents) != len(args.folders) or len({p.name for p in args.folders}) != len(args.folders):
        parser.error("Use distinct folder names and an optional matching parent for each")
    if args.batches is None:
        args.batches = 1 if args.kind == "shift" else 6
    torch.set_num_threads(1)
    for folder, parent in zip(args.folders, parents, strict=True):
        label = args.kind if args.horizon == 1 else f"{args.kind}-{40 * args.horizon}ms"
        target = args.out / label / f"{folder.name}-{args.stage}.json.gz"
        if target.exists() != args.replay:
            raise ValueError(f"Use a fresh output for measurement and an existing file for replay, got {target}")
        data = measure(
            folder,
            args.kind,
            seed=args.seed,
            batch=args.batch,
            parent=parent,
            stage=args.stage,
            batches=args.batches,
            horizon=args.horizon,
        )
        save(target, data, replay=args.replay)
        print("Replayed" if args.replay else "Measured", target.name, flush=True)


if __name__ == "__main__":
    main()
