"""Public held-command forecasts, with paired one- and two-call reads of each checkpoint.

Run with --weight NAME=MODEL.npz for each frozen model. The first is also
the reference for comparisons across checkpoints. No training runtime needed.
"""

import argparse
import io
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path

import numpy as np

from lab.continual.loop import (
    arm_keep,
    hand_response,
    policy,
    reach_many,
    reach_matched,
)
from lab.continual.loop.tables import table

ARMS, AMP = hand_response.ARMS, hand_response.AMP
TICKS, HISTORY = (1, 4, 8), 16
FIRST, N, CANDIDATES = 6020000, 32, 128
BOOT_SEED, BOOT = 6020199, 4096


def panel(n=N):
    """First n shared, feasible, multi-joint targets. No checkpoint enters selection."""
    if type(n) is not int or not 1 <= n <= N:
        raise ValueError(f"Expected 1 to {N} starts")
    seeds = FIRST + np.arange(CANDIDATES)
    worlds = {m: reach_many._world(m, seeds)[0] for m in ARMS}
    targets = np.where((np.arange(len(seeds)) % 2)[:, None], worlds[5].targets, worlds[3].targets)
    keep = np.ones(len(seeds), bool)
    for world in worlds.values():
        links = reach_many.arm.links(world.angles[0])
        pivots = links.cumsum(0) - links
        radii = np.linalg.norm(links.sum(0) - pivots, axis=-1)
        misses = abs(np.linalg.norm(targets[:, None] - pivots, axis=-1) - radii)
        poses = reach_matched._poses(targets, world.limits)
        keep &= (misses.min(1) > reach_many.MISS) & np.isfinite(poses).all(1)
    if keep.sum() < n:
        raise ValueError("Too few common public targets")
    return seeds[keep][:n], targets[keep][:n]


def _history(m, seeds, targets, history=HISTORY):
    """Public random history, with independent command and exploration generators."""
    world = hand_response._world(m, seeds, targets)

    def draws(key, count):
        return np.stack([np.random.default_rng([s, key]).uniform(-1, 1, (count, m)) for s in seeds], 1)

    tape = draws(49103, history)
    noise = draws(121311, history // 2 + 1)
    packets = [(world.observe("full"), np.zeros(len(seeds)))]
    for command in tape:
        reward = reach_many.arm.reward(world.step(command))
        packets.append((world.observe("full"), reward))
    return world, packets, tape, noise


def _warm(net, seeds, packets, tape, noise):
    """Record the issued tape, never the reader's proposed actions."""
    reader = policy.Stream(net, packets[0][0].shape[1], tape.shape[-1], seeds)
    for t, (x, reward) in enumerate(packets):
        reader.receive(x, reward, noise=noise[t // 2], elapsed=0.5 if t else 1.0, price=0.25)
        if t < len(tape):
            reader.issue(tape[t])
    return reader


def _query(reader, command, ticks):
    """Both sensor predictions in pulse.shared_queries units, sharing the first call."""
    if ticks not in TICKS or reader.net.time_feature:
        raise ValueError("Held queries need supported durations and time_feature=False")
    u = np.asarray(command, dtype=np.float32)
    if u.shape != reader.u.shape or not np.isfinite(u).all() or (abs(u) > 1).any():
        raise ValueError("Expected bounded commands per life")
    x, r = reader.x, reader.r
    elapsed = -0.25 * np.log2(ticks) if ticks != 1 else 0.0
    packet = x, np.zeros_like(x), r, np.zeros_like(r), u, reader.noise, elapsed, reader.price
    state, first = reader.net.advance(reader.h, *packet)
    _, second = reader.net.advance(state, *packet)
    return np.stack((first[..., 1].mean(2), second[..., 1].mean(2)))


def _forecast(reader, commands):
    """Axes are depth, duration, start, sign pattern, anonymous sensor."""
    before = reader.h.copy()
    rows = []
    for ticks in TICKS:
        predictions = [_query(reader, np.broadcast_to(u, reader.u.shape), ticks) for u in commands]
        rows.append(np.stack(predictions, axis=2))
    if not np.array_equal(before, reader.h):
        raise ValueError("Private query modified the real state")
    return np.stack(rows, axis=1)


def _physical(world, commands):
    """Simulator labels in single_error units. Each sign pattern forks the warmed world."""
    current = world.observe("full")
    rows = []
    for command in commands:
        branch = deepcopy(world)
        held = np.broadcast_to(command, branch.angles.shape)
        labels = []
        for tick in range(1, max(TICKS) + 1):
            branch.step(held)
            if tick in TICKS:
                labels.append(5 * (branch.observe("full") - current))
        rows.append(np.stack(labels))
    return np.stack(rows, axis=2)


def _signs(m):
    return np.array(list(product((-1.0, 1.0), repeat=m)))


def collect(nets, seeds, targets, *, history=HISTORY):
    """Run in memory, retaining the raw anonymous forecasts and matched labels for rescoring."""
    if type(history) is not int or history not in (15, 16):
        raise ValueError("Use 15 commands for stride-four alignment or 16 for a fresh exploration draw")
    seeds, targets = np.asarray(seeds), np.asarray(targets)
    if not nets or not all(arm_keep._label(name) for name in nets):
        raise ValueError("Supply named checkpoints")
    if any(net.time_feature for net in nets.values()):
        raise ValueError("Held queries require time_feature=False")
    if (
        seeds.ndim != 1
        or not len(seeds)
        or seeds.dtype.kind not in "iu"
        or len(np.unique(seeds)) != len(seeds)
        or targets.shape != (len(seeds), 2)
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Expected distinct seeds and finite targets")
    records = {
        "names": np.array(list(nets)),
        "seeds": seeds.copy(),
        "history": np.array(history),
        "targets": targets.copy(),
        "ticks": np.array(TICKS),
        "amplitude": np.array(AMP),
    }
    for m in ARMS:
        commands = AMP * _signs(m)
        world, packets, tape, noise = _history(m, seeds, targets, history)
        records[f"predicted{m}"] = np.stack(
            [_forecast(_warm(net, seeds, packets, tape, noise), commands) for net in nets.values()]
        )
        records[f"actual{m}"] = _physical(world, commands)
        # Signs and ordering cancel in squared errors. Only the scorer sees this mask.
        records[f"hand{m}"] = world.sensors[0] >= 3 * m
    return records


def measure(paths, *, n=N, history=HISTORY):
    """Hash the very bytes read by the standard checkpoint loader."""
    raw = {name: Path(path).read_bytes() for name, path in paths.items()}
    identities = arm_keep._ids(raw)
    nets = {name: policy.load(io.BytesIO(data))[0] for name, data in raw.items()}
    return collect(nets, *panel(n), history=history) | {"sha256": np.array(list(identities.values()))}


def _parts(values, signs):
    """Orthogonal projection on sign main effects, followed by all interactions of order >=2."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite forecast or label")
    centered = values - values.mean(-2, keepdims=True)
    main = signs @ (signs.T @ centered) / len(signs)
    return main, centered - main


def _orders(values, signs):
    """Orthogonal projection on exactly two distinct signs and all interactions."""
    main, higher = _parts(values, signs)
    columns = np.stack([signs[:, i] * signs[:, j] for i, j in combinations(range(signs.shape[1]), 2)], axis=1)
    pairs = columns @ (columns.T @ higher) / len(signs)
    return main, pairs, higher


def _weights(n, draws):
    counts = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), size=draws)
    return np.column_stack((np.ones(n), counts.T))


def _scores(predicted, actual, weights):
    """Per-checkpoint and depth. Pool squared effects across starts before each ratio."""

    def sums(x):
        return np.square(x).sum(axis=(-2, -1)) @ weights

    energy = sums(actual)
    if np.any(energy <= 0):
        raise ValueError("Undefined skill for zero physical effect")
    skill = 1 - sums(predicted - actual) / energy
    gain = np.sqrt(sums(predicted)[..., 0] / energy[0])
    return skill, gain, energy[0]


def summary(data, *, draws=BOOT):
    """Pair every depth, duration, arm and model on the same resampled starts."""
    weights = _weights(len(data["seeds"]), draws)
    rows = []
    for m in ARMS:
        signs = _signs(m)
        hand = data[f"hand{m}"][:, None, :]
        for k, ticks in enumerate(TICKS):
            estimates = _orders(data[f"predicted{m}"][:, :, k], signs)
            labels = _orders(data[f"actual{m}"][k], signs)
            for effect, p, y in zip(("main", "pair", "interaction"), estimates, labels, strict=True):
                for region, mask in (("packet", 1), ("hand", hand)):
                    skill, gain, energy = _scores(p * mask, y * mask, weights)
                    rows.append(
                        {
                            "arm": m,
                            "ms": 40 * ticks,
                            "effect": effect,
                            "region": region,
                            "skill": skill,
                            "gain": gain,
                            "target_ss": energy,
                        }
                    )
    return rows


def _interval(delta):
    lo, hi = np.quantile(delta[1:], (0.025, 0.975))
    return f"{delta[0]:+.6g} [{lo:+.6g}, {hi:+.6g}]"


def results(data):
    names = data["names"].tolist()
    rows = summary(data)
    blocks = [
        "# Held motor signs on public arms",
        (
            f"Each checkpoint received the same {len(data['seeds'])} starts and {int(data['history'])} random commands on each "
            f"arm. All sign combinations at ±{AMP} fork the last packet. Each duration starts afresh. Call two "
            "reuses the same private packet and the first call's state. No predicted observations enter the model."
        ),
        (
            "Main effects are individual sign terms. Pair uses exactly two signs. Interaction includes pairs and all higher orders. All exclude the "
            "mean. Skill is one minus total squared error divided by physical sum of squares (SS). Gain is the "
            "forecast to physical RMS ratio. SS uses five times the sensor increment. Only scoring identifies "
            "the two hand sensors."
        ),
        (
            f"Pointwise 95% intervals resample paired starts {BOOT:,} times (seed {BOOT_SEED}). They exclude "
            "training variation. The schedules are imposed on each checkpoint, irrespective of how it was trained."
        ),
    ]
    for region in ("packet", "hand"):
        comparisons, changes = [], []
        for row in rows:
            if row["region"] != region:
                continue
            key = row["arm"], row["ms"], row["effect"]
            for i, name in enumerate(names):
                one, two = row["skill"][i]
                comparisons.append(
                    (
                        name,
                        *key,
                        f"{row['target_ss']:.5g}",
                        f"{one[0]:+.6g}",
                        f"{two[0]:+.6g}",
                        _interval(two - one),
                        *(f"{v:.5g}" for v in row["gain"][i]),
                    )
                )
                if i:
                    base_one, base_two = row["skill"][0]
                    changes.append(
                        (name, *key, _interval(one - base_one), _interval(two - base_two), _interval(two - base_one))
                    )
        columns = "Checkpoint|Joints|ms|Effect"
        blocks += [
            f"## {region.capitalize()}",
            table(columns + "|Target SS|One|Two|Two − one [95%]|Gain one|Gain two", comparisons),
        ]
        if changes:
            blocks += [
                f"### Paired skill changes from {names[0]}",
                table(columns + "|One − one [95%]|Two − two [95%]|Two − one [95%]", changes),
            ]
    if "sha256" in data:
        blocks.append(table("Checkpoint|SHA-256", zip(names, data["sha256"], strict=True)))
    blocks.append(f"Measurement SHA-256 `{arm_keep._digest(data)}`.")
    return "\n\n".join(blocks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight", action="append", required=True, metavar="NAME=MODEL.npz")
    parser.add_argument("--starts", type=int, default=N)
    parser.add_argument("--history", type=int, choices=(15, 16), default=HISTORY)
    args = parser.parse_args(argv)
    paths = {}
    for pair in args.weight:
        name, _, path = pair.partition("=")
        if not path or not arm_keep._label(name) or name in paths:
            parser.error("Use a distinct NAME=MODEL.npz for each checkpoint")
        paths[name] = Path(path)
    print(results(measure(paths, n=args.starts, history=args.history)))


if __name__ == "__main__":
    main()
