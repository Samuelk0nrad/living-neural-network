"""Vary only the numerical shape of synthetic rewards on matched training episodes."""

import hashlib
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import (
    balanced,
    control_choice,
    control_selection,
    demo,
    latency_selection,
    latency_training,
    rank_training,
    reached_branches,
    ring,
    scale_current,
    screen,
    selection,
)
from .core import train
from .data import LENGTH, SHAPES
from .run import arguments, run
from .worlds import FAMILIES

CASES = {
    "base": ("identity", 0.0),
    "mild": ("curve", 0.225),
    "strong": ("curve", 0.45),
    "contrast": ("contrast", 0.45),
}
ARCHIVES = screen.ROOT / "reward-shape"
SOURCE = scale_current.SOURCE.with_name("reward-shape.json")


def signs(init, layout, delays):
    """A separate stream balances signs inside each layout, family and delay."""
    rng = np.random.default_rng([init, 2367, layout])
    groups = np.split(np.arange(len(delays)), len(FAMILIES))
    result = np.ones(len(delays))
    for group in groups:
        for delay in np.unique(delays[group]):
            indices = group[delays[group] == delay]
            if len(indices) % 2:
                raise ValueError("Use an even number of episodes per family, layout and delay")
            result[rng.permutation(indices)[: len(indices) // 2]] = -1
    return result


def transform(reward, sign, case):
    """Apply one increasing function to all labels of an episode, including the branches."""
    if case not in CASES or reward.ndim != 2 or sign.shape != (len(reward),):
        raise ValueError("Expected one sign per episode and a known transformation")
    if not np.all(np.abs(sign) == 1) or not np.all(np.abs(reward) <= 1):
        raise ValueError("Expected signs ±1 and bounded rewards")
    kind, amount = CASES[case]
    if kind == "identity":
        return reward
    offset = 1 - reward**2
    if kind == "contrast":
        offset *= reward
    return reward + amount * sign[:, None] * offset


def labelled(init, layout, n, history, case):
    """Keep the original observations, goals, commands and branch order."""
    lag = latency_training.delays(init, layout, n, "ends")
    x, u, y, scores = reached_branches.labelled(
        init, layout, n, history, variant="future", ticks=4, delay_ticks=lag
    )
    return x, u, y, transform(scores, signs(init, layout, lag), case)


def margins(reward):
    """True mean advantage of holding the sampled motor command over holding zero."""
    forks = reward[:, LENGTH:].reshape(len(reward), len(rank_training.PREFIXES), 2, 2)
    return forks[:, :, 0].mean(axis=-1) - forks[:, :, 1].mean(axis=-1)


def audit_labels():
    """Count reversals of two-step preferences on the same unique training forks."""
    flips = dict.fromkeys(CASES, 0)
    total = 0
    for init, layout in product(selection.INITS, range(len(SHAPES))):
        n = 4096 // len(SHAPES)
        rewards = labelled(init, layout, n, 8, "base")[-1]
        sign = signs(init, layout, latency_training.delays(init, layout, n, "ends"))
        original = margins(rewards)
        total += original.size
        for case in CASES:
            updated = margins(transform(rewards, sign, case))
            flips[case] += int(np.count_nonzero(updated * original < 0))
    return total, flips


def fit(init, case, *, episodes=4096, epochs=8):
    """Follow latency_training.fit with only the reward transformation inserted before packing."""
    if case not in CASES or episodes < 1 or episodes % (4 * len(SHAPES) * len(FAMILIES)):
        raise ValueError("Expected a known case and equal blocks of signs and motor delays")
    net = balanced.BalancedProbe(init, "motion", True)
    data = []
    for layout in range(len(SHAPES)):
        labels = labelled(init, layout, episodes // len(SHAPES), net.history, case)
        data.append(rank_training.pack_branches(*labels, net.history, zero=True))
    steps = train(rank_training.RankLoss(net, 60.0), data, init, epochs=epochs, batch=32)
    return net, steps


def pretrain(init, case, archives):
    latency_selection.seeds(init)
    net, updates = fit(init, case)
    if updates != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Unexpected update or parameter budget")
    if case == "base":
        scale_current.verify_weights(net, init, scale_current.REFERENCE)
    path = archives / f"{case}-{init}.npz"
    demo.save(net, path)
    row = {
        "init": init,
        "case": case,
        "updates": updates,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return row


def validate(raw):
    """Require the complete set of training runs before evaluating any of them."""
    if (
        {k: tuple(v) for k, v in raw["cases"].items()} != CASES
        or [(r["case"], r["init"]) for r in raw["runs"]] != list(product(CASES, selection.INITS))
        or any(r["updates"] != 8192 or len(bytes.fromhex(r["sha256"])) != 32 for r in raw["runs"])
    ):
        raise ValueError("Unexpected reward shape training records")


def measure(record, archives):
    init, case = record["init"], record["case"]
    draws = latency_selection.seeds(init)
    path = archives / f"{case}-{init}.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Checkpoint changed after training")
    net = selection.configure(demo.load(path, centered=True), "p0.001")
    row = {**record, **control_selection.assess(net, 4, "radius-square", draws)}
    if case == "base":
        scale_current.verify_default(row, json.loads(control_choice.SOURCE.read_text()))
    path.with_suffix(".json").write_text(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    means = [np.mean([s["mean"] for s in row[key]]) for key in ("trials", "delayed")]
    print(f"{case} {init} {means[0]:+.5f} {means[1]:+.5f}", flush=True)
    return row


def report(raw):
    """Derive paired changes and absolute goal scores from the saved visits."""
    validate(raw)
    if (
        tuple(raw["inits"]) != selection.INITS
        or tuple(raw["bodies"]) != screen.BODIES or tuple(raw["families"]) != ring.FAMILIES
        or raw["lives"] != selection.LIVES
        or (raw["ticks"], raw["calibration"], raw["proposals"]) != (4, "p0.001", "radius-square")
    ):
        raise ValueError("Unexpected selection protocol")
    reference = json.loads(control_choice.SOURCE.read_text())
    for row in raw["runs"]:
        if row["case"] == "base":
            scale_current.verify_default(row, reference)
    scores = control_choice.summarize_runs(raw["runs"], dict.fromkeys(CASES, 4), latency_selection.seeds)
    lines = [
        "| Setting | Ordinary | Δ | Wins | 40 ms | Δ | Wins | Failures | Delayed failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for case, values in scores.items():
        fields = [case]
        for key in ("main", "delayed"):
            delta = values[key] - scores["base"][key]
            fields.append(f"{values[key].mean():+.5f}")
            fields.extend((f"{delta.mean():+.5f}", f"{(delta > 0).sum()}/6") if case != "base" else ("—", "—"))
        for key in ("trials_failures", "delayed_failures"):
            fields.append(" / ".join(map(str, values[key])))
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "| Setting | Center | Ring | Ring benefit | Wins | Reversal | Moving | Moving benefit | Wins |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case, values in scores.items():
        fields = [case]
        for key in ("center", "ring", "feedback", "reversal", "moving", "moving_benefit"):
            fields.append(f"{values[key].mean():+.5f}")
            if key in ("feedback", "moving_benefit"):
                wins = (values[key] > scores["base"][key]).sum()
                fields.append(f"{wins}/6" if case != "base" else "—")
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--train-only", action="store_true")
    phase.add_argument("--reuse", type=Path, help="Reuse a training manifest from --train-only")
    phase.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        print(report(json.loads(args.output.read_text())))
        raise SystemExit
    manifest = args.reuse or (args.output if args.train_only else args.archives / "training.json")
    if not args.reuse:
        run(
            SimpleNamespace(output=manifest, jobs=args.jobs),
            [(i, k, args.archives) for k, i in product(CASES, selection.INITS)],
            pretrain,
            cases=CASES,
        )
    if not args.train_only:
        training = json.loads(manifest.read_text())
        validate(training)
        run(
            args,
            [(r, args.archives) for r in training["runs"]],
            measure,
            cases=CASES,
            inits=selection.INITS,
            bodies=screen.BODIES,
            families=ring.FAMILIES,
            lives=selection.LIVES,
            calibration="p0.001",
            proposals="radius-square",
            ticks=4,
        )
