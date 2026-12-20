"""Replay a reward-based decision or an uninterrupted recurrent lifetime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..transfer import TICKS
from ..worlds.base import DT
from . import balanced, joint
from .context import ContextAgent
from .core import train
from .data import SHAPES, datasets
from .gated import GatedModel, RecurrentAgent
from .generalize import LAYOUTS, PUBLIC, make_body
from .lifetime import STEPS, lifetime, schedule, standard_bodies
from .switch_training import train_switch
from .value import ValueAgent, ValuePredictor, examples
from .wire_memory import WireAgent, WireMemory

FOLDER = Path(__file__).resolve().parents[2] / "research" / "round-5"
CHECKPOINT = FOLDER / "motion-0.npz"
FORMAT = "round-5.motion.1"
RECURRENT = FOLDER / "switch-gru-0.npz"
GRU_FORMAT = "round-5.switch-gru.1"
JOINT = FOLDER / "wire-gru-70.npz"
JOINT_FORMAT = "round-5.wire-gru.1"
CENTERED = FOLDER / "centered-motion-200.npz"
CENTERED_FORMAT = "round-5.centered-motion.1"


def pretrain():
    model = ValuePredictor(0, motion=True)
    data = datasets(0, 4096, shapes=SHAPES, prepare=examples)
    train(model, data, 0, epochs=8)
    return model


def save(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if (
        isinstance(model, balanced.BalancedProbe)
        and model.centered
        and model.mode == "motion"
        and (model.width, model.history, model.readout[0].size, model.penalty) == (48, 8, 24, 0.01)
    ):
        version = CENTERED_FORMAT
    elif isinstance(model, WireMemory) and (model.width, model.history) == (46, 8):
        version = JOINT_FORMAT
    elif isinstance(model, GatedModel) and model.width == 32:
        version = GRU_FORMAT
    elif (
        type(model) is ValuePredictor
        and model.motion
        and (model.width, model.history, model.readout[0].size) == (48, 8, 24)
    ):
        version = FORMAT
    else:
        raise ValueError("Unsupported demo architecture")
    with path.open("wb") as stream:
        np.savez(stream, format=version, **{f"w{i}": w for i, w in enumerate(model.weights)})


def load(path=None, *, recurrent=False, wire=False, centered=False):
    """Load fixed-shape numeric weights only. No optimizer or previous life is restored."""
    if sum((wire, recurrent, centered)) > 1:
        raise ValueError("Select exactly one demonstration architecture")
    if centered:
        model, version, default = balanced.BalancedProbe(200, "motion", True), CENTERED_FORMAT, CENTERED
    elif wire:
        model, version, default = WireMemory(70), JOINT_FORMAT, JOINT
    elif recurrent:
        model, version, default = GatedModel(0), GRU_FORMAT, RECURRENT
    else:
        model, version, default = ValuePredictor(0, motion=True), FORMAT, CHECKPOINT
    names = [f"w{i}" for i in range(len(model.weights))]
    with np.load(path or default, allow_pickle=False) as arrays:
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
    wire = isinstance(model, WireMemory)
    weighted = isinstance(model, balanced.BalancedProbe)
    if weighted:
        agent = ContextAgent(model, "frozen", seed)
    else:
        agent = (WireAgent if wire else ValueAgent)(model, "slow", seed)
    body = make_body(name, seed)
    agent.connect(len(body.observation) + 1, body.motors)
    before = np.append(body.observation, 0.0)
    for t, (explore, action, proposals) in enumerate(schedule(seed, 0, body.motors, STEPS, grid=False)):
        if not explore:
            forecast = agent.forecasts(before, proposals, horizon=2)
            chosen = int(forecast.sum(axis=1).argmax())
            action = proposals[chosen]
            state = agent.past.T.tolist() if wire else None
            gains = model.adjust(agent.memory, agent.past)[-1][:, 0].tolist() if weighted else None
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
                **({"gains": gains, "frozen": True} if weighted else {}),
                **({"state": state, "next_state": agent.past.T.tolist()} if wire else {}),
            }
        before = after
    raise RuntimeError("No free choice on this schedule")


def record_lifetime(model, seed):
    """Re-score only issued commands before each update and retain all six live visits."""
    events = []

    def observe(agent, before, command, random, reward, crashes):
        prediction = agent.forecasts(before, command[None], horizon=1)[0, 0]
        if not events or len(events[-1]["commands"]) == STEPS:
            events.append(
                {
                    "updates": agent.optimizer.steps,
                    "sensors": len(before) - 1,
                    "motors": len(command),
                    "commands": [],
                    "predictions": [],
                    "rewards": [],
                    "exploration": [],
                    "crash_count": [],
                }
            )
        current = events[-1]
        current["commands"].append(command.tolist())
        current["predictions"].append(float(prediction))
        current["rewards"].append(float(reward))
        current["exploration"].append(bool(random))
        current["crash_count"].append(int(crashes))

    life = joint.evaluate(model, "slow", "lab", seed, observer=observe)
    for visit, series in zip(life["visits"], events, strict=True):
        series["name"] = joint.ROUTES["lab"][visit["body"]]
        series["summary"] = visit
    return {"seed": seed, "step_ms": round(TICKS * DT * 1000), "visits": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Override the saved demonstration model")
    parser.add_argument(
        "--train-to", type=Path, help="Pretrain the selected model, save fresh weights here and replay them"
    )
    parser.add_argument("--body", choices=(*LAYOUTS, *PUBLIC), help="Inspect one action on this interface")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--recurrent", action="store_true", help="Replay the GRU on the six-visit arm and drone route")
    group.add_argument("--centered", action="store_true", help="Inspect centered motion weights on the tracker")
    group.add_argument(
        "--joint", action="store_true", help="Replay the flexible GRU lifetime or inspect a decision with --body"
    )
    parser.add_argument("--timeline", action="store_true", help="Include every issued command and outcome with --joint")
    parser.add_argument(
        "--seed", type=int, help="Trial seed (6000 for a decision, 3000 recurrent, 14000 joint life, 27100 centered)"
    )
    parser.add_argument("--output", type=Path, help="Write the record to a JSON file")
    args = parser.parse_args()
    if args.recurrent and args.body:
        parser.error("--recurrent uses its own six-visit route")
    whole_joint = args.joint and not args.body
    if args.timeline and not whole_joint:
        parser.error("--timeline requires --joint without a single --body")
    default_seed = 3000 if args.recurrent else 14000 if whole_joint else 27100 if args.centered else 6000
    seed = args.seed if args.seed is not None else default_seed
    if seed < 0:
        parser.error("--seed must be nonnegative")
    if args.train_to and args.weights:
        parser.error("Choose either --train-to or --weights")
    if args.train_to:
        if args.centered:
            model, _ = balanced.fit(200, "motion", True)
        elif args.joint:
            model, _ = joint.fit(70, learned=True, switched=True)
        else:
            model = train_switch(0) if args.recurrent else pretrain()
        save(model, args.train_to)
    model = load(args.train_to or args.weights, recurrent=args.recurrent, wire=args.joint, centered=args.centered)
    if args.timeline:
        record = record_lifetime(model, seed)
    elif whole_joint:
        record = joint.evaluate(model, "slow", "lab", seed)
        record["bodies"] = list(joint.ROUTES["lab"])
    elif args.recurrent:
        rows = lifetime(RecurrentAgent(model, "slow", seed), seed, standard_bodies(seed))
        record = {"seed": seed, "bodies": ["arm", "delayed_arm", "raw_drone"], "visits": rows}
    else:
        record = trace(model, args.body or ("tracker" if args.centered else "arm"), seed)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    else:
        print(json.dumps(record, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
