"""Replay a reward-based decision or an uninterrupted recurrent lifetime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .core import train
from .data import SHAPES, datasets
from .gated import GatedModel, RecurrentAgent
from .generalize import LAYOUTS, PUBLIC, make_body
from .lifetime import STEPS, lifetime, schedule, standard_bodies
from .switch_training import train_switch
from .value import ValueAgent, ValuePredictor, examples

FOLDER = Path(__file__).resolve().parents[2] / "research" / "round-5"
CHECKPOINT = FOLDER / "motion-0.npz"
FORMAT = "round-5.motion.1"
RECURRENT = FOLDER / "switch-gru-0.npz"
GRU_FORMAT = "round-5.switch-gru.1"


def pretrain():
    model = ValuePredictor(0, motion=True)
    data = datasets(0, 4096, shapes=SHAPES, prepare=examples)
    train(model, data, 0, epochs=8)
    return model


def save(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(model, GatedModel) and model.width == 32:
        version = GRU_FORMAT
    elif (
        isinstance(model, ValuePredictor)
        and model.motion
        and (model.width, model.history, model.readout[0].size) == (48, 8, 24)
    ):
        version = FORMAT
    else:
        raise ValueError("Unsupported demo architecture")
    with path.open("wb") as stream:
        np.savez(stream, format=version, **{f"w{i}": w for i, w in enumerate(model.weights)})


def load(path=CHECKPOINT, *, recurrent=False):
    """Load fixed-shape numeric weights only. No optimizer or previous life is restored."""
    model = GatedModel(0) if recurrent else ValuePredictor(0, motion=True)
    version = GRU_FORMAT if recurrent else FORMAT
    names = [f"w{i}" for i in range(len(model.weights))]
    with np.load(path, allow_pickle=False) as arrays:
        if sorted(arrays.files) != sorted(["format", *names]) or arrays["format"].item() != version:
            raise ValueError("Unexpected model format")
        for key, w in zip(names, model.weights, strict=True):
            saved = arrays[key]
            if saved.shape != w.shape or saved.dtype != w.dtype or not np.isfinite(saved).all():
                raise ValueError(f"Invalid parameter {key}")
            w[:] = saved
    return model


def trace(model, name, seed):
    """Stop at the first free choice. Record only the outcome of the action actually taken."""
    agent = ValueAgent(model, "slow", seed)
    body = make_body(name, seed)
    agent.connect(len(body.observation) + 1, body.motors)
    before = np.append(body.observation, 0.0)
    for t, (explore, action, proposals) in enumerate(schedule(seed, 0, body.motors, STEPS, grid=False)):
        if not explore:
            forecast = agent.forecasts(before, proposals, horizon=2)
            chosen = int(forecast.sum(axis=1).argmax())
            action = proposals[chosen]
        reward = body.step(action)
        after = np.append(body.observation, reward)
        agent.observe(action, after - before, before=before)
        if not explore:
            return {
                "body": name,
                "seed": seed,
                "step": t + 1,
                "parameters": sum(w.size for w in model.weights),
                "history": model.history,
                "readings": before[:-1].tolist(),
                "previous": float(before[-1]),
                "proposals": proposals.tolist(),
                "forecasts": forecast.tolist(),
                "chosen": chosen,
                "observed": reward,
                "next": after[:-1].tolist(),
            }
        before = after
    raise RuntimeError("No free choice on this schedule")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Override the saved seed-0 model")
    parser.add_argument("--train-to", type=Path, help="Pretrain seed 0, save fresh weights here and replay them")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--body", choices=(*LAYOUTS, *PUBLIC), help="Inspect one action on this interface (default arm)")
    group.add_argument("--recurrent", action="store_true", help="Replay the GRU on the six-visit arm and drone route")
    parser.add_argument("--seed", type=int, help="Life seed (6000 for one decision, 3000 for the GRU)")
    parser.add_argument("--output", type=Path, help="Write the record to a JSON file")
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else (3000 if args.recurrent else 6000)
    if seed < 0:
        parser.error("--seed must be nonnegative")
    if args.train_to and args.weights:
        parser.error("Choose either --train-to or --weights")
    if args.train_to:
        save(train_switch(0) if args.recurrent else pretrain(), args.train_to)
    default = RECURRENT if args.recurrent else CHECKPOINT
    model = load(args.train_to or args.weights or default, recurrent=args.recurrent)
    if args.recurrent:
        rows = lifetime(RecurrentAgent(model, "slow", seed), seed, standard_bodies(seed))
        record = {"seed": seed, "bodies": ["arm", "delayed_arm", "raw_drone"], "visits": rows}
    else:
        record = trace(model, args.body or "arm", seed)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    else:
        print(json.dumps(record, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
