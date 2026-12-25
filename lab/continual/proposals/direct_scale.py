"""Nested data, capacity and optimizer-step comparisons for direct continuous proposals."""

import argparse
import hashlib
import json
from functools import lru_cache
from itertools import product
from time import perf_counter

import numpy as np

from .. import worlds
from ..data import SHAPES
from ..trust import generate, scenes
from . import dataset, direct, direct_study, spec

STREAM = 11136
SEEDS = (1001, 1002, 1003, 1004)
SIZES = (8192, 32768)
WIDTHS = (16, 48)
UPDATES = (256, 1024)


def indices(seed):
    """Select whole pairs once per layout and family, then gather every cut for those pairs."""
    n = dataset.SPLITS["train"][0]
    if n != 256 or len(scenes.CUTS) != 8:
        raise ValueError("Unexpected training shape")
    result = []
    for motors in (1, 2, 3):
        selections = []
        for layout, (_, m) in enumerate(SHAPES):
            if m != motors:
                continue
            for slot in range(len(worlds.FAMILIES)):
                rng = np.random.default_rng([seed, STREAM, layout, slot])
                pairs = np.sort(rng.choice(n // 2, n // 8, replace=False))
                rows = (2 * pairs[:, None] + np.arange(2)).ravel()
                for _ in scenes.CUTS:
                    selections.append(n * len(selections) + rows)
        result.append(np.concatenate(selections))
    return result


def subset(blocks, seed):
    """Take a quarter of the training worlds in their original order, without replacement."""
    result = []
    for i, (block, rows) in enumerate(zip(blocks, indices(seed), strict=True)):
        if block["commands"].shape[2] != i + 1 or any(len(x) != 4 * len(rows) for x in block.values()):
            raise ValueError("Expected complete training blocks in motor order")
        result.append({k: v[rows] for k, v in block.items()})
    return result


@lru_cache(maxsize=32)
def schedule(seed, size, epochs):
    """Use exactly the batch and noise fingerprint of proposals.fit.schedule."""
    if size not in SIZES or size * epochs // direct.BATCH not in UPDATES:
        raise ValueError("Unexpected training allocation")
    h = hashlib.sha256()
    steps = 0
    for i, rows, noise in direct.batches(seed, [size // 4, size // 2, size // 4], [1, 2, 3], epochs=epochs):
        h.update(bytes([i]))
        h.update(rows.tobytes())
        h.update(noise.tobytes())
        steps += 1
    if steps != size * epochs // direct.BATCH:
        raise ValueError("Unexpected optimizer step count")
    return h.hexdigest()


CACHE = spec.CACHE / "direct-scale"
ARCHIVE = spec.DATA / "direct-scale.npz"
PAGE = spec.ROOT / "direct-scale.md"
MARKER = "## Scale measurements"
CELLS = tuple(product(WIDTHS, SIZES, UPDATES))
KEYS = tuple(f"w{w}-n{n}-s{s}" for w, n, s in CELLS)
SHIFTS = tuple("shift-" + k for k in KEYS)
ALL = ("baseline", "sign", *KEYS, *SHIFTS)


def epochs(n, steps):
    return steps * direct.BATCH // n


def save(file, arrays):
    tmp = file.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(file)


def load(file):
    with np.load(file, allow_pickle=False) as store:
        return dict(store)


def run(seed, device):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    dataset.collect(seed, "train", device, resume=True)
    full = dataset.load(seed, "train")
    small = subset(full, seed)
    data = {SIZES[0]: small, SIZES[1]: full}
    source = json.loads(dataset.path(seed, "train").with_suffix(".json").read_text())
    rows = {
        "seed": np.array(seed),
        "rank": np.array(spec.rank(seed)[1]),
        "device": np.array(device),
        "train": np.array(source["sha256"]),
        "subset": np.array(generate.digest({f"{j + 1}/{k}": a for j, b in enumerate(small) for k, a in b.items()})),
        "selection": np.concatenate(indices(seed)),
        "cells": np.array(CELLS),
    }
    methods = {"sign": {}}
    seconds, signatures, schedules = [], [], []
    for key, (width, size, steps) in zip(KEYS, CELLS, strict=True):
        passes = epochs(size, steps)
        schedules.append(schedule(seed, size, passes))
        start = perf_counter()
        w = direct.fit("direct-select", data[size], seed=seed, device=device, width=width, epochs=passes)
        seconds.append(perf_counter() - start)
        signatures.append(generate.digest(w))
        for name, value in w.items():
            rows[f"{key}/{name}"] = value
        methods[key] = w
        methods[f"shift-{key}"] = w

    rows["elapsed"] = np.array(seconds)
    rows["schedule"] = np.array(schedules)
    rows["weights"] = np.array(signatures)
    magnitudes = {k: [] for k in KEYS}

    def propose(case, w, h, u, probes, forecasts, probe_scores, noise):
        if case == "sign":
            return np.sign(noise)
        if case in SHIFTS:
            h, u = np.roll(h, 2, axis=0), np.roll(u, 2, axis=0)
        x = direct.propose("direct-select", w, h, u, noise)
        if case in KEYS:
            magnitudes[case].append(abs(x).reshape(-1))
        return x

    observed = dataset.evaluate(methods, init=seed, device=device, proposer=propose)
    for key in ("motors", "step", "layout", "family"):
        rows[key] = observed["baseline"][key]
    rows["dev"] = np.array([generate.digest(observed[k]) for k in ALL])
    for key in ("selected", "best"):
        rows[key] = np.stack([observed[k][key] for k in ALL])
    rows["saturated"] = np.array([int((np.concatenate(magnitudes[k]) > 0.95).sum()) for k in KEYS])
    rows["draws"] = np.array([sum(v.size for v in magnitudes[k]) for k in KEYS])
    save(CACHE / f"scale-{seed}.npz", rows)
    print(seed, {k: round(float(v.mean()), 7) for k, v in zip(ALL, rows["selected"], strict=True)}, flush=True)


def collect(device):
    CACHE.mkdir(parents=True, exist_ok=True)
    for i in SEEDS:
        run(i, device)


def pack(records):
    """Preserve every score and fitted weight in one numeric archive."""
    data = {k: np.stack([r[k] for r in records]) for k in records[0]}
    data["fingerprint"] = np.array(generate.digest(data))
    validate(data)
    return data


def metadata():
    """Expected simulator layout and temporal order of the shared development states."""
    return np.repeat(
        np.array(
            [(m, t, i, j) for i, (_, m) in enumerate(SHAPES) for j in range(len(worlds.FAMILIES)) for t in scenes.CUTS]
        ),
        dataset.SPLITS["dev"][0],
        axis=0,
    )


def parameters(width):
    return sum(v.size for v in direct._init(0, width).values())


def validate(data):
    n = len(SEEDS)
    names = {k for k in data if k != "fingerprint"}
    if data["fingerprint"].item() != generate.digest({k: data[k] for k in names}):
        raise ValueError("Invalid archive digest")
    if not np.array_equal(data["seed"], SEEDS) or not np.array_equal(
        data["cells"], np.broadcast_to(np.array(CELLS), (n, len(CELLS), 3))
    ):
        raise ValueError("Unexpected seed or study cell")
    layout = metadata()
    if layout.shape != (4096, 4):
        raise ValueError("Unexpected number of development decisions")
    for pos, k in enumerate(("motors", "step", "layout", "family")):
        if not np.array_equal(data[k], np.broadcast_to(layout[:, pos], (n, len(layout)))):
            raise ValueError("Different development layout, checkpoint or mechanism")
    for k in ("best", "selected"):
        if data[k].shape != (n, len(ALL), len(layout)) or not (np.abs(data[k]) <= 1).all():
            raise ValueError("Incomplete or invalid measured returns")
    if (data["best"] < data["selected"]).any():
        raise ValueError("Selected return above the maximum")
    if any(data[k].shape != (n, len(CELLS)) for k in ("saturated", "draws", "elapsed", "schedule", "weights")):
        raise ValueError("Invalid training or saturation records")
    if not np.isfinite(data["elapsed"]).all() or (data["elapsed"] <= 0).any():
        raise ValueError("Invalid post-training timing")
    draws = int(((10 + 2 * (layout[:, 1] % 2)) * layout[:, 0]).sum())
    if not (data["draws"] == draws).all() or not ((data["saturated"] >= 0) & (data["saturated"] <= draws)).all():
        raise ValueError("Inconsistent motor budget")
    original = {x["seed"]: x for x in direct_study.validate(json.loads(direct_study.ARCHIVE.read_text()))}
    if data["dev"].shape != (n, len(ALL)):
        raise ValueError("Missing simulator digests")
    for j, seed in enumerate(SEEDS):
        if not np.array_equal(data["selection"][j], np.concatenate(indices(seed))):
            raise ValueError("Wrong small-world subset")
        pilot = original[seed]
        if (
            data["rank"][j] != pilot["rank"]
            or data["train"][j] == data["subset"][j]
            or data["train"][j] == pilot["draws"]
        ):
            raise ValueError("Different frozen rank or repeated training stream")
        for i, k in enumerate(("baseline", "sign")):
            if data["dev"][j, i] != pilot["dev"][k]:
                raise ValueError("Development trajectory changed")
            for field in ("best", "selected"):
                if abs(data[field][j, i].mean() - pilot["groups"]["0"][k][field]) > 1e-12:
                    raise ValueError("Different development control reward")
        for i, (width, size, steps) in enumerate(CELLS):
            if data["schedule"][j, i] != schedule(seed, size, epochs(size, steps)):
                raise ValueError("Different sample order or noise")
            key = KEYS[i] + "/"
            w = {k.removeprefix(key): v[j] for k, v in data.items() if k.startswith(key)}
            if generate.digest(w) != data["weights"][j, i]:
                raise ValueError("Generator weights changed")
            shapes = {**direct._init(seed, width), "mean": np.zeros((1, 128)), "scale": np.ones((1, 128))}
            if w.keys() != shapes.keys() or any(
                v.shape != shapes[k].shape or not np.isfinite(v).all() for k, v in w.items()
            ):
                raise ValueError("Unexpected generator shape")
            first = KEYS[CELLS.index((WIDTHS[0], size, UPDATES[0]))]
            if any(not np.array_equal(w[name], data[f"{first}/{name}"][j]) for name in ("mean", "scale")):
                raise ValueError("Normalization changed across matched training sets")
    return data


def summarize(data):
    """Paired contrasts within the four frozen fit blocks, retaining motor-specific averages."""
    y = data["selected"]
    return {
        "selected": y.mean(-1),
        "best": data["best"].mean(-1),
        "clip": data["saturated"] / data["draws"],
        "history": (y[:, 2 : 2 + len(CELLS)] - y[:, 2 + len(CELLS) :]).mean(-1),
        "motors": np.stack([y[:, :, data["motors"][0] == m].mean(-1) for m in (1, 2, 3)], axis=-1),
    }


def comparisons():
    for w in WIDTHS:
        yield f"More data at eight passes, width {w}", (w, 32768, 1024), (w, 8192, 256)
    for w, s in product(WIDTHS, UPDATES):
        yield f"More data, width {w}, {s:,} updates", (w, 32768, s), (w, 8192, s)
    for n, s in product(SIZES, UPDATES):
        yield f"Wider, {n:,} states, {s:,} updates", (48, n, s), (16, n, s)
    for w, n in product(WIDTHS, SIZES):
        yield f"More updates, width {w}, {n:,} states", (w, n, 1024), (w, n, 256)


def tables(data):
    summary = summarize(validate(data))
    y = summary["selected"]
    best = summary["best"]
    lines = [
        MARKER,
        "",
        (
            f"Original sampler mean selected reward {y[:, 0].mean():.6f}. Sign-only control {y[:, 1].mean():.6f}. "
            "Higher reward is better. Best is the true return of the most rewarding option in hindsight. "
            "Record benefit is the selected reward minus the result of shifting only the generator's history. "
            "Saturation counts the fraction of generated coordinates above 0.95 in absolute value. "
            "Seconds are median wall times for the training call on the RTX 4080 SUPER with other tasks running. "
            "The first call can include device initialization. Data generation, evaluation and validation are separate."
        ),
        "",
        "| Width | States | Passes | Updates | Selected | Best | Record benefit | Saturation | Seconds |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for j, (w, n, s) in enumerate(CELLS):
        lines.append(
            f"| {w} | {n:,} | {epochs(n, s)} | {s:,} | {y[:, j + 2].mean():.6f} | {best[:, j + 2].mean():.6f} | "
            f"{summary['history'][:, j].mean():+.6f} | {summary['clip'][:, j].mean() * 100:.2f}% | {np.median(data['elapsed'][:, j]):.3f} |"
        )
    lines += [
        "",
        "### Paired changes in selected reward",
        "",
        (
            "Positive numbers favor the larger budget. More data increases 8,192 to 32,768 states. "
            "Wider increases hidden width from 16 to 48. More updates increases 256 to 1,024 optimizer steps. "
            "The first two rows change data and update counts together. The remaining rows change one factor at a time."
        ),
        "",
        "| Comparison | Mean | 1001 | 1002 | 1003 | 1004 | Wins |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, a, b in comparisons():
        diff = y[:, 2 + CELLS.index(a)] - y[:, 2 + CELLS.index(b)]
        lines.append(
            f"| {label} | {diff.mean():+.6f} | "
            + " | ".join(f"{d:+.6f}" for d in diff)
            + f" | {(diff > 0).sum()} / 4 |"
        )
    lines += [
        "",
        "### Change in selected reward relative to the original sampler",
        "",
        (
            "The three columns use the corresponding motor count only. A motor count also identifies a subset "
            "of sensor layouts, so the columns cannot isolate the effect of adding a motor to an otherwise identical body."
        ),
        "",
        "| Width | States | Updates | One motor | Two motors | Three motors |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for j, (w, n, s) in enumerate(CELLS):
        dif = (summary["motors"][:, j + 2] - summary["motors"][:, 0]).mean(0)
        lines.append(f"| {w} | {n:,} | {s:,} | " + " | ".join(f"{x:+.6f}" for x in dif) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--run", action="store_true", help="Collect all fits from the generated training stream")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--publish", action="store_true", help="Replace study data and tables from the local cache")
    action.add_argument(
        "--compare", action="store_true", help="Compare the local replication with the archive except timing"
    )
    args = parser.parse_args()
    if args.run:
        collect(args.device)
    if args.publish or args.compare:
        data = pack([load(CACHE / f"scale-{i}.npz") for i in SEEDS])
        if args.publish:
            text = PAGE.read_text().split(MARKER)[0].rstrip() + "\n\n" + tables(data)
            save(ARCHIVE, data)
            PAGE.write_text(text)
        if args.compare:
            expected = validate(load(ARCHIVE))
            if data.keys() != expected.keys() or any(
                not np.array_equal(data[k], expected[k]) for k in data if k not in ("elapsed", "fingerprint")
            ):
                raise ValueError("Replayed results changed")
    if not args.run or args.publish or args.compare:
        if not PAGE.read_text().endswith(tables(load(ARCHIVE))):
            raise ValueError("Stale scaling tables")
        print("Verified 32 direct proposal fits with nested samples and matched minibatch schedules")


if __name__ == "__main__":
    main()
