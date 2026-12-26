"""Validate independent training rows on paired development starts. No model selection."""

import argparse
import json
from pathlib import Path

import torch

from . import local_study, pulse_control, pulse_eval
from .local_study import VALIDATION, digest, write


def measure(folder, *, seed, batch=48, steps=96, history=16, device="cpu", raw=False, shapes=VALIDATION):
    """Match the test commands and entire life at both stages, even if training used another horizon."""
    manifest = json.loads((folder / "manifest.json").read_text())
    out = {"source": digest(folder / "manifest.json"), "study": manifest["study"]}
    for stage in ("physics", "control"):
        if not any(k.startswith(stage + "-") for k in manifest["files"]):
            continue
        net, cfg = local_study.load(folder, stage, device)
        out[stage] = {}
        # A fixed-length tape keeps the same histories, actions, and world across test horizons.
        for horizon in sorted({1, cfg.horizon, cfg.refresh_horizon or 1, *cfg.held_ticks}):
            out[stage][f"pulse{horizon}"] = pulse_eval.evaluate(
                net,
                cfg.lessons,
                shapes=shapes,
                batch=batch,
                history=history,
                seed=seed,
                horizon=horizon,
                tape_steps=history + max(8, cfg.horizon, cfg.refresh_horizon, *cfg.held_ticks),
                query_ticks=horizon if cfg.held_ticks else 1,
            )
        if stage == "control":
            out[stage]["act"] = pulse_control.evaluate(
                net, cfg.lessons, shapes=shapes, batch=batch, steps=steps, seed=seed + 1, raw=raw
            )
    return out


def describe(report):
    """One line per packed optimization for quick inspection."""

    def rows(stage):
        return report.get(stage, {}).get("pulse1", {}).get("by_lesson", {})

    control = report.get("control", {}).get("act", {}).get("by_lesson", {})
    for x in report["study"]["lessons"]:
        name = x["name"]
        selected = [rows(k).get(name, {}).get("single", {}) for k in ("physics", "control")]
        values = [part.get(key) for part in selected for key in ("direction", "skill", "gain")]
        values.extend(control.get(name, {}).get(key) for key in ("mean", "last"))
        print(name, *(round(x, 4) if x is not None else "n/a" for x in values), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2320000)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--history", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--raw", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    for folder in args.folders:
        path = args.out / f"{folder.name}.json"
        if path.exists() != args.replay:
            raise ValueError(f"Expected a new path for evaluation or an existing file for replay at {path}")
        data = measure(
            folder,
            seed=args.seed,
            batch=args.batch,
            steps=args.steps,
            history=args.history,
            device=args.device,
            raw=args.raw,
        )
        if args.replay:
            if json.loads(path.read_text()) != data:
                raise ValueError(f"Different evaluation at {path}")
        else:
            write(path, data)
        print("Replayed" if args.replay else "Measured", folder, flush=True)
        describe(data)


if __name__ == "__main__":
    main()
