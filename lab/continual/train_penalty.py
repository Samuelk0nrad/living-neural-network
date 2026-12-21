"""Vary reward fitting during pretraining, keeping the 80 ms controller fixed at deployment."""

import hashlib
import json
from copy import copy
from itertools import product
from pathlib import Path

import numpy as np

from ..worlds.base import DT
from . import (
    command_interval,
    control_choice,
    control_selection,
    demo,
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
from .run import arguments, run

ARCHIVES = screen.ROOT / "train-penalty"
SOURCE = control_choice.SOURCE.with_name("train-penalty.json")
CONTROLLER = "p0.001/radius-square"
FAMILY, TICKS, CALIBRATION, SAMPLING = control_selection.CASES[CONTROLLER]
EPISODES, EPOCHS = 4096, 8
DEFAULT = "current"
# One factor varies at a time. The baseline is common to both comparisons.
CASES = {
    "matched": (0.001, 60),
    DEFAULT: (0.01, 60),
    "absolute": (0.01, 0),
    "ridge-0.003": (0.003, 60),
    "ridge-0.03": (0.03, 60),
    "ridge-0.1": (0.1, 60),
    "relative-20": (0.01, 20),
    "relative-180": (0.01, 180),
}
ORDER = tuple(sorted(CASES, key=lambda case: (CASES[case][1] != 60, *CASES[case])))


def fit(init, case, *, episodes=EPISODES, epochs=EPOCHS):
    """Change the existing objective after sampling. Audit every minibatch in order."""
    latency_selection.seeds(init)
    if case not in CASES:
        raise ValueError("Unknown training setting")
    penalty, strength = CASES[case]
    stream = hashlib.sha256()

    def record(*arrays):
        for array in arrays:
            stream.update(np.asarray(array.shape, dtype=np.int64).tobytes())
            stream.update(np.ascontiguousarray(array).view(np.uint8))

    class AuditedLoss(rank_training.RankLoss):
        def __init__(self, model, original_strength):
            if (model.penalty, original_strength) != CASES[DEFAULT]:
                raise ValueError("The reference training objective changed")
            record(*model.weights)
            model.penalty = penalty
            super().__init__(model, strength)

        def loss_and_gradients(self, packed, actions, target):
            record(packed, actions, target)
            return super().loss_and_gradients(packed, actions, target)

    net, steps = latency_training.fit(
        init, FAMILY, ticks=TICKS, episodes=episodes, epochs=epochs, objective=AuditedLoss
    )
    return net, steps, stream.hexdigest()


def measure(init, case, archives, reference):
    draws = latency_selection.seeds(init)
    base, steps, stream = fit(init, case)
    if steps != 8192 or sum(w.size for w in base.weights) != 4058:
        raise RuntimeError("Training budget changed")
    if case == DEFAULT:
        scale_current.verify_weights(base, init, reference)
    path = archives / f"{case}-{init}.npz"
    # The checkpoint format stores arrays only, with the original constructor
    # defaults. The training penalty belongs to the study record.
    snapshot = copy(base)
    snapshot.penalty = CASES[DEFAULT][0]
    demo.save(snapshot, path)
    net = selection.configure(base, CALIBRATION)
    if (net.penalty, net.variant) != (0.001, "full-slope"):
        raise RuntimeError("Deployment calibration changed")
    record = {
        "init": init,
        "case": case,
        "updates": steps,
        "parameters": sum(w.size for w in net.weights),
        "training_sha256": stream,
        "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        **control_selection.assess(net, TICKS, SAMPLING, draws),
    }
    if case == DEFAULT:
        scale_current.verify_default(record, json.loads(control_choice.SOURCE.read_text()))
    path.with_suffix(".json").write_text(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    means = [np.mean([s["mean"] for s in record[key]]) for key in ("trials", "delayed")]
    print(f"{case} {init} {means[0]:+.5f} {means[1]:+.5f}", flush=True)
    return record


def scores(raw):
    """Verify matched inputs, measured controls and every scheduled selection visit."""
    if (
        {k: tuple(v) for k, v in raw["cases"].items()} != CASES
        or raw["controller"] != CONTROLLER
        or (raw["episodes"], raw["epochs"]) != (EPISODES, EPOCHS)
        or tuple(raw["bodies"]) != screen.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or raw["lives"] != selection.LIVES
        or raw["duration"] != command_interval.DURATION
        or raw["dt"] != DT
        or raw["delay"] != timing_check.DELAY
        or [(r["case"], r["init"]) for r in raw["runs"]] != list(product(CASES, selection.INITS))
    ):
        raise ValueError("Unexpected pretraining comparison")
    streams = {}
    reference = json.loads(control_choice.SOURCE.read_text())
    for row in raw["runs"]:
        if row["parameters"] != 4058 or row["updates"] != 8192:
            raise ValueError("Wrong size or training budget")
        for field in ("weights_sha256", "training_sha256"):
            if len(bytes.fromhex(row[field])) != 32:
                raise ValueError("Invalid training or checkpoint digest")
        digest = row["training_sha256"]
        if streams.setdefault(row["init"], digest) != digest:
            raise ValueError("Unmatched initial weights, training records or shuffle")
        if row["case"] == DEFAULT:
            scale_current.verify_default(row, reference)
    if len(set(streams.values())) != len(selection.INITS):
        raise ValueError("Duplicate training stream")
    result = control_choice.summarize_runs(raw["runs"], dict.fromkeys(ORDER, TICKS), latency_selection.seeds)
    for metrics in result.values():
        metrics["joint"] = (metrics["main"] + metrics["delayed"]) / 2
    return result


def report(raw):
    values = scores(raw)
    baseline = values[DEFAULT]
    lines = [
        "### Control",
        "",
        "| Ridge | Weight | Ordinary | Wins | 40 ms | Wins | Mean | Δ mean | Wins | 95% interval |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    n = len(selection.INITS)
    draws = np.indices((n,) * n).reshape(n, -1).T
    for case, metrics in values.items():
        fields = list(map(str, CASES[case]))
        for key in ("main", "delayed", "joint"):
            delta = metrics[key] - baseline[key]
            fields.append(f"{metrics[key].mean():+.4f}")
            if key == "joint":
                fields.append(f"{delta.mean():+.4f}" if case != DEFAULT else "—")
            fields.append(f"{(delta > 0).sum()}/{n}" if case != DEFAULT else "—")
        joint = metrics["joint"] - baseline["joint"]
        low, high = np.quantile(joint[draws].mean(axis=1), [0.025, 0.975])
        fields.append(f"[{low:+.4f}, {high:+.4f}]" if case != DEFAULT else "—")
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            "### Failures and goal changes",
            "",
            "| Ridge | Weight | Failures | Delayed failures | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |",
            "| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for case, metrics in values.items():
        fields = list(map(str, CASES[case]))
        for key in ("trials_failures", "delayed_failures"):
            fields.append(" / ".join(map(str, metrics[key])))
        keys = ("center", "ring", "feedback", "reversal", "moving", "moving_benefit")
        fields.extend(f"{metrics[k].mean():+.4f}" for k in keys)
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            "### Mean reward by body",
            "",
            "Each score gives equal weight to ordinary and delayed visits.",
            "",
            "| Ridge | Weight | " + " | ".join(transfer_results.NAMES[k] for k in screen.BODIES) + " |",
            "| ---: | ---: |" + " ---: |" * len(screen.BODIES),
        ]
    )
    for case in values:
        fields = list(map(str, CASES[case]))
        for body in screen.BODIES:
            data = [
                trial["mean"]
                for row in raw["runs"]
                if row["case"] == case
                for trial in row["trials"] + row["delayed"]
                if trial["body"] == body
            ]
            fields.append(f"{np.mean(data):+.4f}")
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--reference", type=Path, default=scale_current.REFERENCE)
    parser.add_argument("--report-only", action="store_true", help="Validate the saved records and print tables")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 6:
        parser.error("Choose between one and six workers")
    if not args.report_only:
        run(
            args,
            [(i, k, args.archives, args.reference) for k, i in product(CASES, selection.INITS)],
            measure,
            cases=CASES,
            controller=CONTROLLER,
            episodes=EPISODES,
            epochs=EPOCHS,
            bodies=screen.BODIES,
            families=ring.FAMILIES,
            lives=selection.LIVES,
            dt=DT,
            duration=command_interval.DURATION,
            delay=timing_check.DELAY,
        )
    print(report(json.loads(args.output.read_text())))
