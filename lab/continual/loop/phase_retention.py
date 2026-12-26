"""Replay matched motor-effect forecasts through the three Longer training stages."""

import argparse
import csv
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import archive, capacity, cohort, policy
from . import influence_probe as probe

RESULTS = cohort.FOLDER / "probes" / "phase-retention"
BODIES = ("arm", "rover", "tracker", "polar")
FITS = tuple(range(1240, 1246))
STAGES = capacity.STAGES
STARTS = tuple(range(2214000, 2214064))
CLOCKS = (80, 40)
PULSES = 32
CASES = ("correct", "switched", "recovered8", "coasts")
COMMANDS = probe.queries(2)
METRICS = ("sign", "cosine", "scale", "skill", "joint_sign", "rank")


def checkpoints():
    """Check the shared history and online parent before pairing a fit's three checkpoints."""
    models, sources = [], []
    for fit in FITS:
        row = tuple(capacity.model("longer", fit, stage) for stage in STAGES)
        if any(net.query != "single" or net.width != 128 for net in row):
            raise ValueError(f"Unexpected Longer network for fit {fit}")
        models.append(row)
        physics, goals, _ = row
        a, b = physics.read[1].astype(float), goals.read[1].astype(float)
        scale = (b @ a) / (a @ a)
        residual = np.linalg.norm(b - scale * a) / np.linalg.norm(b)
        hashes = {stage: archive.digest(capacity.path("longer", fit, stage)) for stage in STAGES}
        sources.append({"fit": fit, **hashes, "goal_scale": scale, "relative_residual": residual})
    return models, sources


def restore(physics, later):
    """Replace only the final sensor-motion row and its bias, leaving both inputs immutable."""
    read, bias = later.read.copy(), later.read_bias.copy()
    read[1], bias[1] = physics.read[1], physics.read_bias[1]
    return replace(later, read=read, read_bias=bias)


def trajectory(body, seeds, ms):
    worlds, mapping, tape = probe.trajectory(body, seeds, PULSES)
    if ms == 40:
        return worlds, mapping, tape
    if ms != 80:
        raise ValueError("Unsupported history cadence")
    # Keep the command draws but hold each for four ticks and draw new noise at every packet.
    worlds, mapping = probe.setup(body, seeds)
    x = [np.stack([w.observation for w in worlds])]
    reward = [np.zeros(len(worlds))]
    for command in probe.apply(tape.sent, mapping):
        reward.append(probe.move(worlds, command, 4))
        x.append(np.stack([w.observation for w in worlds]))
    noise = np.stack([np.random.default_rng([s, 121311]).uniform(-1, 1, (len(x), 2)) for s in seeds], 1)
    return worlds, mapping, probe.History(np.array(x), np.array(reward), tape.sent, noise.astype(np.float32))


def predict(net, seeds, tape, ms):
    if ms == 40:
        return probe.predict(net, seeds, tape, COMMANDS)
    reader = policy.Stream(net, tape.x.shape[-1], tape.sent.shape[-1], seeds)
    for t, (x, reward, noise) in enumerate(zip(tape.x, tape.reward, tape.noise, strict=True)):
        reader.receive(x, reward, elapsed=1.0, price=0.0, noise=noise)
        if t < len(tape.sent):
            reader.issue(tape.sent[t])
    p = np.stack([reader.forecast(np.broadcast_to(q, reader.u.shape))[0] for q in COMMANDS], 1).astype(float)
    return p - p[:, :1]


def forks80(worlds, mapping):
    readings = []
    for command in COMMANDS:
        copies = deepcopy(worlds)
        probe.move(copies, probe.apply(np.broadcast_to(command, mapping.shape[:2]), mapping), 4)
        readings.append(np.stack([w.observation for w in copies]))
    return np.stack(readings, 1) - readings[0][:, None]


def collect(body, seeds, ms, models):
    """Commit every forecast before scoring either horizon at the common endpoint."""
    worlds, mapping, tape = trajectory(body, seeds, ms)
    switched = np.stack([probe.old_wiring(2, s) for s in seeds])
    views = (tape, tape.suffix(0, switched), tape.suffix(8, switched), tape.suffix(0))
    estimates = np.stack([[[predict(net, seeds, view, ms) for view in views] for net in row] for row in models])
    restored = np.stack([[predict(restore(row[0], net), seeds, tape, ms) for net in row[1:]] for row in models])
    targets = {40: probe.forks(worlds, mapping, COMMANDS), 80: forks80(worlds, mapping)}
    return estimates, restored, targets


def scores(predictions, target):
    """Return one metric vector per fit, stage and (if present) history condition."""
    values = np.empty((*predictions.shape[:-3], len(METRICS)))
    for index in np.ndindex(values.shape[:-1]):
        result = probe.metrics(predictions[index], target, COMMANDS)
        metrics = {**result["single"], "joint_sign": result["joint"]["sign"], "rank": result["rank"]}
        values[index] = [metrics[key] for key in METRICS]
    if not np.isfinite(values).all():
        raise ValueError("Missing or nonfinite motor-effect scores")
    return values


def resample(predictions, target, draws):
    """Reweight complete starts, pooling sensor effects within a body and keeping fits paired."""
    axes = slice(1, 1 + 2 * COMMANDS.shape[1])
    y = target[:, axes]
    support = draws @ abs(y).sum((1, 2))
    if (support <= 0).any():
        raise ValueError("Missing single-motor effects in a resampled body")
    # The denominator is common to all fits within each draw. Average numerators first.
    signed = (np.sign(predictions[..., axes, :]) * y).sum((-2, -1)).mean(0)
    return 0.5 + 0.5 * np.einsum("dn,scn->dsc", draws, signed) / support[:, None, None]


def intervals(samples):
    """The first row contains the original starts once each. Other rows are bootstrap draws."""
    correct, switched, recovered, _ = samples.transpose(2, 0, 1)
    physics, goals, online = correct.T
    gain = correct - switched
    effects = {
        "goals_minus_physics": goals - physics,
        "online_minus_goals": online - goals,
        "online_minus_physics": online - physics,
        "online_gain_minus_physics_gain": gain[:, 2] - gain[:, 0],
    }
    for i, stage in enumerate(STAGES):
        effects[stage + "_wiring_gain"] = gain[:, i]
        effects[stage + "_8_gain"] = recovered[:, i] - switched[:, i]
    for name, effect in effects.items():
        low, high = np.quantile(effect[1:], (0.025, 0.975))
        yield {"contrast": name, "estimate": effect[0], "low": low, "high": high}


def evaluate(models):
    n = len(STARTS)
    rng = np.random.default_rng(2214064)
    draws = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=10000)))
    detail, means, changes, restored = [], [], [], []
    for ms in CLOCKS:
        values = {t: [] for t in CLOCKS}
        signs = {t: [] for t in CLOCKS}
        for body in BODIES:
            predictions, replaced, targets = collect(body, STARTS, ms, models)
            for target_ms, target in targets.items():
                values[target_ms].append(scores(predictions, target))
                signs[target_ms].append(resample(predictions, target, draws))
            for fit, row in zip(FITS, scores(replaced, targets[ms]), strict=True):
                for stage, metrics in zip(STAGES[1:], row, strict=True):
                    label = {"ms": ms, "body": body, "fit": fit, "stage": stage}
                    restored.append({**label, **dict(zip(METRICS, metrics, strict=True))})
            print(f"Measured {body} at {ms} ms", flush=True)
        for t in CLOCKS:
            clocks = {"history_ms": ms, "target_ms": t}
            mean = np.mean(values[t], axis=(0, 1))
            sampled = np.mean(signs[t], axis=0)
            np.testing.assert_allclose(sampled[0], mean[..., METRICS.index("sign")], atol=1e-12, rtol=0)
            changes.extend({**clocks, **row} for row in intervals(sampled))
            for s, stage in enumerate(STAGES):
                for c, case in enumerate(CASES):
                    label = {**clocks, "stage": stage, "case": case}
                    means.append({**label, **dict(zip(METRICS, mean[s, c], strict=True))})
                    for body, group in zip(BODIES, values[t], strict=True):
                        for fit, row in zip(FITS, group, strict=True):
                            metrics = dict(zip(METRICS, row[s, c], strict=True))
                            detail.append({**label, "body": body, "fit": fit, **metrics})
    return {"by_fit.csv": detail, "summary.csv": means, "intervals.csv": changes, "restored.csv": restored}


def check(path, rows):
    """Check all cells in order, including exact source hashes and fit labels."""
    with path.open(encoding="utf-8", newline="") as stream:
        saved = csv.reader(stream)
        if next(saved, None) != list(rows[0]):
            raise ValueError(f"Different columns in {path}")
        for line, (record, row) in enumerate(zip(saved, rows, strict=True), 2):
            for cell, (key, value) in zip(record, row.items(), strict=True):
                if isinstance(value, (float, np.floating)):
                    match = np.isfinite(value) and np.isclose(float(cell), value, rtol=1e-6, atol=1e-7)
                else:
                    match = cell == str(value)
                if not match:
                    raise ValueError(f"{path} line {line}, {key} differs from replay")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write CSVs to a new directory instead of checking the archive")
    args = parser.parse_args(argv)
    if args.out is not None and args.out.exists():
        parser.error("--out must be a new directory")
    models, sources = checkpoints()
    if args.out is None:
        check(RESULTS / "checkpoints.csv", sources)
        for name, rows in evaluate(models).items():
            check(RESULTS / name, rows)
        print(f"Matched {RESULTS}")
    else:
        tables = {"checkpoints.csv": sources, **evaluate(models)}
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in tables.items():
            with (args.out / name).open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
