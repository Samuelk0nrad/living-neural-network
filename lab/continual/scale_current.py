"""Vary simulation episodes and passes over them for the same selected 80 ms controller."""

import hashlib
import json
from copy import deepcopy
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
    screen,
    selection,
    timing_check,
)
from .run import arguments, run

ARCHIVES = screen.ROOT / "current-budget"
REFERENCE = screen.ROOT / "latency-selection"
SOURCE = control_choice.SOURCE.with_name("current-budget.json")
CONTROLLER = "p0.001/radius-square"
FAMILY, TICKS, CALIBRATION, SAMPLING = control_selection.CASES[CONTROLLER]
PASSES = {4096: (4, 8, 16), 8192: (4, 8)}
CASES = {f"{n}x{k}": (n, k) for n, epochs in PASSES.items() for k in epochs}
DEFAULT = "4096x8"
CONTRASTS = (
    ("Extra passes", "4096x4", DEFAULT),
    ("Extra passes", DEFAULT, "4096x16"),
    ("Extra passes", "8192x4", "8192x8"),
    ("Fixed updates", DEFAULT, "8192x4"),
    ("Fixed updates", "4096x16", "8192x8"),
    ("Fixed passes", "4096x4", "8192x4"),
    ("Fixed passes", DEFAULT, "8192x8"),
)


def updates(episodes, epochs):
    return episodes * len(rank_training.PREFIXES) // 32 * epochs


def checkpoints(init, episodes, epochs):
    """Take a snapshot on entry to the next batch, after the last Adam update.

    The optimizer, batches and shuffle stream belong to the unchanged trainer.
    """
    latency_selection.seeds(init)
    if not epochs or tuple(sorted(set(epochs))) != epochs or epochs[0] < 1:
        raise ValueError("Expected increasing positive epoch boundaries")
    pending = {updates(episodes, k): k for k in epochs[:-1]}
    models = {}

    class Recorder(rank_training.RankLoss):
        steps = 0

        def loss_and_gradients(self, packed, actions, target):
            if self.steps in pending:
                models[pending[self.steps]] = deepcopy(self.model)
            self.steps += 1
            return super().loss_and_gradients(packed, actions, target)

    model, steps = latency_training.fit(
        init, FAMILY, ticks=TICKS, episodes=episodes, epochs=epochs[-1], objective=Recorder
    )
    models[epochs[-1]] = model
    if tuple(models) != epochs or steps != updates(episodes, epochs[-1]):
        raise RuntimeError("Training budget changed")
    return models


def verify_weights(net, init, reference):
    latency_selection.seeds(init)
    path = reference / f"{FAMILY}-{TICKS}-{init}.npz"
    if path.is_file():
        prior = demo.load(path, centered=True)
    else:
        # A fresh checkout contains the recorded scores but not the cache.
        # Verify the snapshot against an uninterrupted ordinary fit instead.
        print(f"Recreating missing reference for fit {init}", flush=True)
        prior, _ = latency_training.fit(init, FAMILY, ticks=TICKS)
    if any(not np.array_equal(a, b) for a, b in zip(net.weights, prior.weights, strict=True)):
        raise ValueError(f"Different weights at the default budget for fit {init}")


def verify_default(row, source):
    measured = {k: row[k] for k in ("init", "trials", "delayed", "goals", "moving")}
    expected = [r for r in source["runs"] if r["case"] == CONTROLLER and r["init"] == row["init"]]
    if expected != [{"case": CONTROLLER, **measured}]:
        raise ValueError("Default outcomes do not reproduce the selected controller")


def measure(init, episodes, archives, reference):
    draws = latency_selection.seeds(init)
    models = checkpoints(init, episodes, PASSES[episodes])
    records = []
    for k, net in models.items():
        case = f"{episodes}x{k}"
        if case == DEFAULT:
            verify_weights(net, init, reference)
        path = archives / f"{case}-{init}.npz"
        demo.save(net, path)
        print(f"Trained {case} {init}", flush=True)
    for k, net in models.items():
        case = f"{episodes}x{k}"
        path = archives / f"{case}-{init}.npz"
        net = selection.configure(net, CALIBRATION)
        row = {
            "init": init,
            "case": case,
            "updates": updates(episodes, k),
            "parameters": sum(w.size for w in net.weights),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            **control_selection.assess(net, TICKS, SAMPLING, draws),
        }
        if case == DEFAULT:
            verify_default(row, json.loads(control_choice.SOURCE.read_text()))
        path.with_suffix(".json").write_text(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        means = [np.mean([s["mean"] for s in row[key]]) for key in ("trials", "delayed")]
        print(f"Scored {case} {init} {means[0]:+.5f} {means[1]:+.5f}", flush=True)
        records.append(row)
    return records


def scores(raw):
    """Keep scores paired by initialization and check the complete selection design."""
    if (
        raw["controller"] != CONTROLLER
        or {k: tuple(v) for k, v in raw["cases"].items()} != CASES
        or tuple(raw["bodies"]) != screen.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or raw["lives"] != selection.LIVES
        or raw["duration"] != command_interval.DURATION
        or raw["dt"] != DT
        or raw["delay"] != timing_check.DELAY
        or [(r["init"], r["case"]) for r in raw["runs"]] != list(product(selection.INITS, CASES))
    ):
        raise ValueError("Unexpected simulation budget comparison")
    reference = json.loads(control_choice.SOURCE.read_text())
    for row in raw["runs"]:
        if row["parameters"] != 4058 or row["updates"] != updates(*CASES[row["case"]]):
            raise ValueError("Incorrect size or update count")
        if row["case"] == DEFAULT:
            verify_default(row, reference)
    result = control_choice.summarize_runs(raw["runs"], dict.fromkeys(CASES, TICKS), latency_selection.seeds)
    for metrics in result.values():
        metrics["joint"] = (metrics["main"] + metrics["delayed"]) / 2
    return result


def report(raw):
    values = scores(raw)
    lines = [
        "### Control and failures",
        "",
        "| Episodes × passes | Updates | Ordinary | 40 ms | Equal mean | Failures | Delayed failures |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for case, metrics in values.items():
        fields = [case, f"{updates(*CASES[case]):,}"]
        fields.extend(f"{metrics[k].mean():+.4f}" for k in ("main", "delayed", "joint"))
        for key in ("trials_failures", "delayed_failures"):
            fields.append(" / ".join(map(str, metrics[key])))
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            "### Paired changes",
            "",
            "| Comparison | From | To | Ordinary | Fits | 40 ms | Fits | Equal mean | Fits | 95% interval |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    n = len(selection.INITS)
    # Six fits allow enumeration of every ordered bootstrap resample.
    draws = np.indices((n,) * n).reshape(n, -1).T
    for comparison, baseline, candidate in CONTRASTS:
        fields = [comparison, baseline, candidate]
        for k in ("main", "delayed", "joint"):
            delta = values[candidate][k] - values[baseline][k]
            fields.extend((f"{delta.mean():+.4f}", f"{(delta > 0).sum()}/{n}"))
            if k == "joint":
                low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                fields.append(f"[{low:+.4f}, {high:+.4f}]")
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            "### Changing goals",
            "",
            "| Episodes × passes | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for case, metrics in values.items():
        keys = ("center", "ring", "feedback", "reversal", "moving", "moving_benefit")
        fields = [case, *(f"{metrics[k].mean():+.4f}" for k in keys)]
        lines.append("| " + " | ".join(fields) + " |")
    lines.extend(
        [
            "",
            "### Per-body reward",
            "",
            "Each cell gives ordinary reward followed by reward with 40 ms of motor delay.",
            "",
            "| Body | " + " | ".join(CASES) + " |",
            "| --- |" + " ---: |" * len(CASES),
        ]
    )
    for name in screen.BODIES:
        fields = [name]
        for case, metrics in values.items():
            delayed = [t["mean"] for r in raw["runs"] if r["case"] == case for t in r["delayed"] if t["body"] == name]
            fields.append(f"{metrics[name].mean():+.4f} / {np.mean(delayed):+.4f}")
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--report-only", action="store_true", help="Validate the saved records and print tables")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 8:
        parser.error("Choose between one and eight workers")
    if not args.report_only:
        run(
            args,
            [(i, n, args.archives, args.reference) for i, n in product(selection.INITS, PASSES)],
            measure,
            flatten=True,
            cases=CASES,
            controller=CONTROLLER,
            bodies=screen.BODIES,
            families=ring.FAMILIES,
            lives=selection.LIVES,
            dt=DT,
            duration=command_interval.DURATION,
            delay=timing_check.DELAY,
        )
    print(report(json.loads(args.output.read_text())))
