"""Change the second training command on paired forks while keeping the live planner fixed."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from ..worlds.base import DT
from . import (
    balanced,
    center_path,
    command_interval,
    control_choice,
    control_selection,
    demo,
    diverse_training,
    latency_selection,
    latency_training,
    rank_training,
    ring,
    scale_current,
    screen,
    selection,
    timing_check,
    transfer_results,
)
from .core import train
from .data import LENGTH, SHAPES
from .goals import shifted_examples
from .run import arguments, run
from .worlds import FAMILIES, Batch

CASES = ("base", "common-random", "common-zero", "mixed")
ARCHIVES = screen.ROOT / "second-action"
SOURCE = control_choice.SOURCE.with_name("second-action.json")
EPISODES, EPOCHS, BATCH = 4096, 8, 32
CONTRAST = 60.0
PROFILE, TICKS, CALIBRATION, SAMPLING = control_selection.CASES["p0.001/radius-square"]


def sequences(init, layout, slot, actions, case):
    """Return episode × fork × branch × time × wire. The first pair is always command vs zero."""
    if case not in CASES:
        raise ValueError("Unknown second-command treatment")
    offered = actions[:, rank_training.PREFIXES]
    first = np.stack((offered, np.zeros_like(offered)), axis=2)
    if case == "base":
        second = first
    elif case == "common-zero":
        second = np.zeros_like(first)
    else:
        rng = np.random.default_rng([init, 1817, layout, slot])
        second = np.broadcast_to(rng.uniform(-1, 1, offered.shape)[:, :, None], first.shape)
        if case == "mixed":
            # Use exactly half the forks of each episode. Their random commands
            # match the independent-command arm, including for delayed motors.
            n = len(rank_training.PREFIXES)
            order = rng.permuted(np.broadcast_to(np.arange(n), first.shape[:2]), axis=1)
            second = np.where((order < n // 2)[:, :, None, None], second, first)
    return np.stack((first, second), axis=3)


def collect(init, layout, slot, delays, case):
    """Replay the normal path once. Each fork uses only three more simulated commands."""
    sensors, motors = SHAPES[layout]
    rng = np.random.default_rng([init, 30, layout, slot])
    world = Batch(
        rng, len(delays), family=FAMILIES[slot], sensors=sensors, motors=motors, ticks=TICKS, delay_ticks=delays
    )
    actions = rng.uniform(-1, 1, (LENGTH, len(delays), motors)).swapaxes(0, 1)
    plans = sequences(init, layout, slot, actions, case)
    readings = [world.observation]
    outcomes = []
    for t, action in enumerate(actions.swapaxes(0, 1)):
        fork = t % rank_training.STRIDE == rank_training.STRIDE - 1
        if fork:
            other = deepcopy(world)
        world.step(action)
        readings.append(world.observation)
        if fork:
            plan = plans[:, len(outcomes)]
            chosen = deepcopy(world)
            chosen.step(plan[:, 0, 1])
            other.step(plan[:, 1, 0])
            first = other.observation
            other.step(plan[:, 1, 1])
            outcomes.append((world.observation, chosen.observation, first, other.observation))
    endpoints = np.asarray(outcomes).transpose(2, 0, 1, 3)
    return np.stack(readings, axis=1), actions, endpoints, plans


def dataset(init, layout, episodes, history, case):
    """Apply the usual goal transformation once to the main path and every fork."""
    delays = latency_training.delays(init, layout, episodes, PROFILE)
    streams = [collect(init, layout, slot, delay, case) for slot, delay in enumerate(np.split(delays, len(FAMILIES)))]
    observations, actions, endpoints, plans = (np.concatenate(col) for col in zip(*streams, strict=True))
    sensors, motors = SHAPES[layout]
    # Same relabeling as reached_branches.labelled. Only the original 32
    # commands supply possible goal frames, even on the final fork.
    raw = np.concatenate((observations, endpoints.reshape(episodes, -1, sensors)), axis=1)
    rng = np.random.default_rng([init, 940, sensors, motors])
    relabel = shifted_examples(lambda x, u, r, h: r, init)
    old = relabel(raw, actions, np.empty((episodes, raw.shape[1] - 1)), history)
    readings, rewards = diverse_training._relabel(rng, "future", raw, old, trajectory_length=LENGTH)
    packed, first, labels = rank_training.pack_branches(
        readings[:, : LENGTH + 1],
        actions,
        readings[:, LENGTH + 1 :].reshape(endpoints.shape),
        rewards,
        history,
        zero=True,
    )
    pairs = plans.reshape(-1, 2, 2, motors)
    if not np.array_equal(first, pairs[:, :, 0]):
        raise ValueError("Training commands and branches disagree")
    return packed, pairs, labels


class SequenceLoss(rank_training.RankLoss):
    """Supply both executed commands to the existing differentiable two-step forecast."""

    def loss_and_gradients(self, packed, actions, target):
        if actions.ndim != 4 or actions.shape[1:3] != (2, 2) or target.shape[:3] != actions.shape[:3]:
            raise ValueError("Expected matched commands and endpoints for each step of both branches")
        commands = actions.reshape(-1, 2, actions.shape[-1])
        history = packed.repeat(2, axis=0)[:, None]
        return center_path.PairLoss(self, "path").loss_and_gradients(
            np.broadcast_to(history, (len(commands), 2, *packed.shape[1:])),
            commands,
            target.reshape(-1, 2, target.shape[-1]),
        )


def fit(init, case, *, episodes=EPISODES, epochs=EPOCHS):
    if episodes <= 0 or episodes % len(SHAPES) or case not in CASES:
        raise ValueError("Expected a complete set of layouts and a known treatment")
    net = balanced.BalancedProbe(init, "motion", True)
    data = [dataset(init, j, episodes // len(SHAPES), net.history, case) for j in range(len(SHAPES))]
    steps = train(SequenceLoss(net, CONTRAST), data, init, epochs=epochs, batch=BATCH)
    return net, steps


def checkpoint(init, case, archives=ARCHIVES):
    latency_selection.seeds(init)
    model, steps = fit(init, case)
    if steps != 8192 or sum(w.size for w in model.weights) != 4058:
        raise ValueError("Unexpected update or parameter budget")
    if case == "base":
        scale_current.verify_weights(model, init, scale_current.REFERENCE)
    path = archives / f"{case}-{init}.npz"
    demo.save(model, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"Trained {case} {init} {digest}", flush=True)
    return path, steps, digest


def measure(init, case, archives=ARCHIVES):
    path, steps, digest = checkpoint(init, case, archives)
    net = selection.configure(demo.load(path, centered=True), CALIBRATION)
    row = {
        "init": init,
        "case": case,
        "updates": steps,
        "parameters": sum(w.size for w in net.weights),
        "sha256": digest,
        **control_selection.assess(net, TICKS, SAMPLING, latency_selection.seeds(init)),
    }
    if case == "base":
        scale_current.verify_default(row, json.loads(control_choice.SOURCE.read_text()))
    path.with_suffix(".json").write_text(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    means = [np.mean([s["mean"] for s in row[key]]) for key in ("trials", "delayed")]
    print(f"Scored {case} {init} {means[0]:+.5f} {means[1]:+.5f}", flush=True)
    return row


def settings():
    return {
        "cases": CASES,
        "inits": selection.INITS,
        "bodies": screen.BODIES,
        "families": ring.FAMILIES,
        "lives": selection.LIVES,
        "duration": command_interval.DURATION,
        "dt": DT,
        "delay": timing_check.DELAY,
        "ticks": TICKS,
        "calibration": CALIBRATION,
        "proposals": SAMPLING,
        "training": PROFILE,
        "episodes": EPISODES,
        "epochs": EPOCHS,
        "contrast": CONTRAST,
    }


def report(raw):
    """Validate all selection visits and compare each fit against its own reference."""
    rows = raw["runs"]
    expected = json.loads(json.dumps(settings()))
    if any(raw.get(k) != v for k, v in expected.items()) or [(row["case"], row["init"]) for row in rows] != list(
        product(CASES, selection.INITS)
    ):
        raise ValueError("Unexpected second-action study settings")
    reference = json.loads(control_choice.SOURCE.read_text())
    for row in rows:
        if row["updates"] != 8192 or row["parameters"] != 4058 or len(bytes.fromhex(row["sha256"])) != 32:
            raise ValueError("Unexpected fit budget or checkpoint digest")
        if row["case"] == "base":
            scale_current.verify_default(row, reference)
    stats = control_choice.summarize_runs(rows, dict.fromkeys(CASES, TICKS), latency_selection.seeds)
    lines = [
        "| Second command | Ordinary | Change | Fits | 40 ms | Change | Fits | Ordinary failures | 40 ms failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for case, values in stats.items():
        fields = [case]
        for key in ("main", "delayed"):
            delta = values[key] - stats["base"][key]
            fields.append(f"{values[key].mean():+.5f}")
            fields.extend(("—", "—") if case == "base" else (f"{delta.mean():+.5f}", f"{(delta > 0).sum()}/6"))
        for key in ("trials_failures", "delayed_failures"):
            fields.append(" / ".join(map(str, values[key])))
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(["", "| Body | " + " | ".join(CASES) + " |", "| --- |" + " ---: |" * len(CASES)])
    for name in screen.BODIES:
        fields = [transfer_results.NAMES[name]]
        for case, values in stats.items():
            delayed = [t["mean"] for r in rows if r["case"] == case for t in r["delayed"] if t["body"] == name]
            fields.append(f"{values[name].mean():+.4f} / {np.mean(delayed):+.4f}")
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            "| Second command | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for case, values in stats.items():
        keys = ("center", "ring", "feedback", "reversal", "moving", "moving_benefit")
        lines.append("| " + " | ".join([case, *(f"{values[k].mean():+.4f}" for k in keys)]) + " |")
    return "\n".join(lines)


def contrasts(init, episodes=EPISODES):
    """Recreate paired training labels only. Measure changes in reward magnitude and preference."""
    latency_selection.seeds(init)
    n = episodes // len(SHAPES)
    values = []
    for layout in range(len(SHAPES)):
        delays = np.repeat(latency_training.delays(init, layout, n, PROFILE), len(rank_training.PREFIXES))
        choices = []
        for case in CASES:
            packed, commands, labels = dataset(init, layout, n, 8, case)
            gap = labels[:, 0, :, -1].mean(axis=1) - labels[:, 1, :, -1].mean(axis=1)
            shared = packed, commands[:, :, 0], labels[:, :, 0]
            if case == "base":
                reference = gap
                original = shared
            elif any(not np.array_equal(a, b) for a, b in zip(original, shared, strict=True)):
                raise ValueError("A prefix, first command or first outcome changed")
            choices.append(
                [(np.mean(abs(gap[delays == d])), np.mean((gap * reference)[delays == d] < 0)) for d in (0, 2)]
            )
        values.append(choices)
    return np.mean(values, axis=0)


def contrast_report(jobs):
    with ProcessPoolExecutor(max_workers=min(jobs, len(selection.INITS))) as pool:
        measures = np.mean(list(pool.map(contrasts, selection.INITS)), axis=0)
    lines = [
        "| Second command | Ordinary gap | Reversed | 40 ms gap | Reversed |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for case, delays in zip(CASES, measures, strict=True):
        fields = [case]
        for size, changed in delays:
            fields.extend((f"{size:.5f}", f"{changed:.2%}"))
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--report-only", action="store_true", help="Verify and print the saved comparison")
    parser.add_argument("--labels", action="store_true", help="Also recreate the paired training label diagnostic")
    args = parser.parse_args()
    if not args.report_only:
        run(args, [(i, k, args.archives) for k, i in product(CASES, selection.INITS)], measure, **settings())
    print(report(json.loads(args.output.read_text())))
    if args.labels:
        print(contrast_report(args.jobs))
