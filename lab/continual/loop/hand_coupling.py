"""Measure all-motor hand interactions on the fixed public panel and print Markdown."""

import argparse
import hashlib
import io
from copy import deepcopy
from itertools import product

import numpy as np

from lab.continual.loop import arm_keep, arm_probe, flight_budget, hand_response, policy
from lab.continual.loop.tables import table

SOURCE = hand_response.ROOT / "arms" / "hand-response.npz"
SOURCE_SHA = "a572cc77fce23fc96bb6e253f2af4922972cecca69705eb3f8596672d1241703"
NAMES = ("long_run", "course-broad-a-rattle", "course-flight-a-rattle")
ARMS, AMP = hand_response.ARMS, hand_response.AMP
TICKS, HISTORY = (1, 2, 4, 8), 16
BOOT, BOOT_SEED = 4096, 6019699


def _models(data):
    """Use the archive's hashes to bind the exact bytes loaded by each reader."""
    if str(data["digest"]) != SOURCE_SHA:
        raise ValueError("Unexpected hand response archive")
    for name in NAMES:
        j = data["names"].tolist().index(name)
        path = (
            flight_budget.path(name, hand_response.FIT)
            if name == "long_run"
            else hand_response.ROOT / "students" / f"{name}.npz"
        )
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != data["sha256"][j]:
            raise ValueError(f"Unexpected checkpoint for {name}")
        net, _ = policy.load(io.BytesIO(raw))
        if net.query != "single":
            raise ValueError(f"Expected a single private call for {name}")
        yield j, net


def _grid(m):
    """Coast, positive and negative singletons, then the complete sign cube."""
    signs = np.array(list(product((-1.0, 1.0), repeat=m)))
    axes = np.eye(m)
    return signs, AMP * np.vstack((np.zeros(m), axes, -axes, signs))


def _history(m, seeds, targets):
    """Replay the first history of hand_response with one shared tape for all readers."""
    world = hand_response._world(m, seeds, targets)
    noise = np.stack([np.random.default_rng([s, 121311]).uniform(-1, 1, (arm_probe.CYCLES, m)) for s in seeds], 1)
    tape = np.stack([np.random.default_rng([s, 49103]).uniform(-1, 1, (HISTORY, m)) for s in seeds], 1)
    packets = [(world.observe("full"), np.zeros(len(seeds)))]
    for command in tape:
        reward = arm_probe.reward(world.step(command))
        packets.append((world.observe("full"), reward))
    return world, packets, tape, noise


def _forecast(net, seeds, commands, packets, tape, noise):
    """Predict anonymous sensor increments. No simulator state or wiring enters a branch."""
    k, m = commands.shape
    reader = policy.Stream(net, 3 * m + 2, m, seeds)
    for t, (x, reward) in enumerate(packets):
        reader.receive(x, reward, elapsed=0.5 if t else 1.0, price=0.25, noise=noise[t // 2])
        if t < HISTORY:
            reader.issue(tape[t])

    result = np.empty((len(TICKS), len(seeds), k, reader.x.shape[1]))
    before = reader.h.copy()
    # Fork a single start at a time to bound memory on the five-joint arm.
    for i, seed in enumerate(seeds):
        branch = policy.Stream(net, reader.x.shape[1], m, [seed] * k)
        for key in ("h", "x", "r", "noise", "u"):
            setattr(branch, key, np.repeat(getattr(reader, key)[i : i + 1], k, axis=0))
        branch.price = reader.price
        total = np.zeros_like(branch.x, dtype=float)
        for step in range(1, TICKS[-1] + 1):
            motion, reward, _ = branch.forecast(commands)
            total += motion
            if step in TICKS:
                result[TICKS.index(step), i] = total
            if step < TICKS[-1]:
                branch.issue(commands)
                draw = np.broadcast_to(noise[(HISTORY + step) // 2, i], commands.shape)
                branch.receive(branch.x + motion, reward, elapsed=0.5, price=0.25, noise=draw)
    if not np.array_equal(before, reader.h):
        raise ValueError("Private branches mutated the original memory")
    return result


def _hand(predictions, sensors):
    """Undo sensor wiring only for scoring. Commands always stay in anonymous port order."""
    order, signs = sensors
    indices = order.argsort(1)[:, -2:]
    return np.take_along_axis(predictions * signs[None, :, None], indices[None, :, None], axis=-1)


def _physical(world, commands):
    """Hold each command on a separate copy of the same moving arm."""
    branch = deepcopy(world)
    n, k = len(world.angles), len(commands)
    for key in ("angles", "pending", "speed", "targets"):
        setattr(branch, key, np.repeat(getattr(world, key), k, axis=0))
    branch.motors = tuple(np.repeat(v, k, axis=0) for v in world.motors)
    held = np.tile(commands, (n, 1))
    outputs = []
    for step in range(1, TICKS[-1] + 1):
        branch.step(held)
        if step in TICKS:
            outputs.append(branch.offset().reshape(n, k, 2))
    return np.stack(outputs)


def _check_singles(x, reference, m):
    contrast = x[0, :, 1 : 1 + m] - x[0, :, 1 + m : 1 + 2 * m]
    if not np.array_equal(contrast, reference[..., -2:]):
        raise ValueError("40 ms singleton hand contrasts differ from the archive")


def measure():
    """Run the fixed panel. Axes after checkpoint are horizon, start, command and hand coordinate."""
    data = hand_response.read(SOURCE)
    models = list(_models(data))
    records = {"seeds": data["seeds"], "names": np.array(NAMES)}
    for m in ARMS:
        _, commands = _grid(m)
        world, packets, tape, noise = _history(m, data["seeds"], data["targets"])
        predictions = []
        for j, net in models:
            outputs = _forecast(net, data["seeds"], commands, packets, tape, noise)
            hand = _hand(outputs, world.sensors)
            _check_singles(hand, data[f"predicted{m}"][0, j], m)
            predictions.append(hand)
        actual = _physical(world, commands)
        _check_singles(actual, data[f"actual{m}"][0], m)
        records[f"predicted{m}"] = np.stack(predictions)
        records[f"actual{m}"] = actual
    return records


def _parts(x, signs):
    """Separate the singleton sum error from the projection onto interactions of order two and up."""
    m = signs.shape[1]
    effect = x - x[:, :1]
    plus, minus = effect[:, 1 : 1 + m], effect[:, 1 + m : 1 + 2 * m]
    singles = (signs > 0) @ plus + (signs < 0) @ minus
    full = effect[:, 1 + 2 * m :]
    # The complete sign cube makes these columns orthogonal, each with squared norm 2**m.
    basis = np.column_stack((np.ones(len(signs)), signs))
    mixed = full - basis @ (basis.T @ full) / len(signs)
    return full, singles, full - singles, mixed


def _weights(n):
    counts = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), size=BOOT)
    return np.vstack((np.ones(n), counts))


def _scores(predicted, actual, signs, weights):
    full, _, residual, mixed = _parts(actual, signs)
    estimate, singles, error, interaction = _parts(predicted, signs)

    def dot(u, v):
        return weights @ (u * v).sum(axis=(1, 2))

    def skill(u, v):
        return 1 - dot(u - v, u - v) / dot(v, v)

    def rms(u):
        return np.sqrt(dot(u, u)[0] / u.size)

    if not all(np.all(dot(y, y) > 0) for y in (full, residual, mixed)):
        raise ValueError("Undefined skill for zero physical effect")
    scale = rms(interaction) * rms(mixed)
    return {
        "direction": 50 * (1 + np.sum(np.sign(estimate) * full) / abs(full).sum()),
        "full": skill(estimate, full)[0],
        "sum": skill(singles, full)[0],
        "residual_pct": 100 * rms(residual) / rms(full),
        "residual_skill": skill(error, residual)[0],
        "max_residual": abs(error).max(),
        "mixed_pct": 100 * rms(mixed) / rms(full),
        "gain": rms(interaction) / rms(mixed),
        "cosine": dot(interaction, mixed)[0] / (mixed.size * scale) if scale else None,
        "mixed_skill": skill(interaction, mixed),
    }


def _interval(values):
    lo, hi = np.quantile(values[1:], [0.025, 0.975])
    return f"{values[0]:+.5f} [{lo:+.5f}, {hi:+.5f}]"


def results(records):
    """Format the measurements with paired, target-level uncertainty and no timing or local paths."""
    n = len(records["seeds"])
    weights = _weights(n)
    physical, single, later = [], [], []
    for j, name in enumerate(records["names"]):
        for m in ARMS:
            signs, _ = _grid(m)
            for k, step in enumerate(TICKS):
                s = _scores(records[f"predicted{m}"][j, k], records[f"actual{m}"][k], signs, weights)
                ms = step * 40
                if j == 0:
                    physical.append((m, ms, f"{s['residual_pct']:.2f}", f"{s['mixed_pct']:.2f}"))
                row = (
                    name,
                    m,
                    ms,
                    f"{s['direction']:.2f}",
                    f"{s['full']:+.4f}",
                    f"{s['sum']:+.4f}",
                    f"{s['residual_skill']:+.5f}",
                    _interval(s["mixed_skill"]),
                    f"{s['gain']:.6g}",
                )
                if step == 1:
                    single.append((*row, f"{s['max_residual']:.4g}"))
                else:
                    later.append((*row, "—" if s["cosine"] is None else f"{s['cosine']:+.4f}"))
    columns = "Checkpoint|Joints|ms|Direction %|Full skill|Sum skill|R skill|Z skill [95%]|Z gain"
    return "\n\n".join(
        [
            "# How much hand motion depends on motor interactions?",
            (
                f"All three frozen readers share {n} public starts on each simulated arm, {HISTORY} random commands "
                f"per history and identical noise. Sensor and motor permutations and signs are unknown to the reader. "
                f"From each moving state we hold zero, each port alone at ±{AMP}, and every simultaneous sign "
                "combination at that amplitude. Only the scorer decodes target minus fingertip. Every 40 ms "
                "positive-minus-negative singleton contrast exactly matches the archive for both forecasts and physics."
            ),
            "## Physical effects relative to coasting",
            (
                "F is the hand offset under a simultaneous command minus the offset under zero command. "
                "R subtracts the sum of the corresponding single-port effects from F. Z removes the mean and "
                "individual sign terms from F separately per start and coordinate, isolating interactions of "
                "order two and higher. Percentages divide the root mean square (RMS) of R or Z by the RMS of F."
            ),
            table("Joints|ms|R RMS %|Z RMS %", physical),
            "## One private forecast at 40 ms",
            (
                "At a fixed history the reader pools the old state before inserting one command in each motor "
                "column. Averaging the columns makes the forecast additive in exact arithmetic. Max |R| gives "
                "the largest absolute forecast residual in arm lengths. Tiny interactions can reflect float32 rounding."
            ),
            (
                "Direction weights sign agreement by absolute physical F and gives ties half credit. Skill against "
                "zero is one minus total squared error divided by total squared physical effect. Full and Sum compare "
                "predicted F and the sum of predicted singleton effects with physical F. R and Z each compare like "
                "terms in forecasts and physics. Z gain divides predicted Z RMS by physical Z RMS."
            ),
            table(columns + "|Max abs R", single),
            "## Held commands with synthetic feedback at 80–320 ms",
            (
                "Every 40 ms a private copy receives its predicted sensor increments and reward, with a new noise "
                "draw every 80 ms. No future measurements enter the recursion. Z cosine measures alignment between "
                "forecast and physical interactions. A dash means the prediction has zero norm."
            ),
            table(columns + "|Z cosine", later),
            (
                f"Pointwise 95% percentile intervals use {BOOT:,} paired resamples of whole targets (seed {BOOT_SEED}). "
                "All commands, arms, horizons and readers stay together. The intervals exclude training variation "
                "and have no multiplicity correction. This probe of one lineage, amplitude and history type leaves "
                "native closed-loop control, other readouts and transfer to new arms open."
            ),
            f"Hand response SHA-256 `{SOURCE_SHA}`. Measurement SHA-256 `{arm_keep._digest(records)}`.",
        ]
    )


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    print(results(measure()))


if __name__ == "__main__":
    main()
