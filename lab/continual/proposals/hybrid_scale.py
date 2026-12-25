"""Cross proposal width, nested training volume and update count on generated worlds."""

import argparse
import json
from itertools import product
from time import perf_counter

import numpy as np

from ..trust.generate import digest
from . import dataset, direct, direct_scale, hybrid, hybrid_pilot, policy, spec

SEEDS = (1001, 1002, 1003, 1004)
SIZES = (8192, 32768)
WIDTHS = (24, 72)
STEPS = (256, 1024)
CELLS = tuple(product(WIDTHS, SIZES, STEPS))
METHOD = "hybrid-utility"
ARCHIVE = spec.DATA / "hybrid-scale.npz"
NOTE = spec.ROOT / "hybrid-scale.md"
MARKER = "## Measured effects"


def epochs(size, steps):
    if size not in SIZES or steps not in STEPS or direct.BATCH != 256:
        raise ValueError("Invalid hybrid scaling budget")
    return steps * direct.BATCH // size


def identity(init):
    indexes = direct_scale.indices(init)
    return {
        "base": np.array(spec.rank(init)[1]),
        "subset": np.array(digest({str(i): a for i, a in enumerate(indexes)})),
        "schedule": np.array([direct_scale.schedule(init, n, epochs(n, t)) for n, t in product(SIZES, STEPS)]),
    }


def extra(case, weights, *args):
    if case not in labels():
        raise ValueError("Unregistered scaling cell")
    return policy.extra(METHOD, weights, *args)


def labels():
    return [f"{w}/{n}/{t}" for w, n, t in CELLS]


def run(init, device):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data = dataset.load(init, "train")
    row = identity(init)
    source = json.loads(dataset.path(init, "train").with_suffix(".json").read_text())
    row["source"] = np.array(source["sha256"])
    prepared = {}
    prep = []
    for n, blocks in zip(SIZES, (direct_scale.subset(data, init), data), strict=True):
        s = perf_counter()
        prepared[n] = [hybrid._prepare(block, METHOD) for block in blocks]
        prep.append(perf_counter() - s)
    row["prep"] = np.array(prep)
    seconds, peak, ids = [], [], []
    methods = {}
    for key, (width, n, steps) in zip(labels(), CELLS, strict=True):
        segments = prepared[n]
        rng = direct.batches(
            init, [len(b[0]) for b in segments], [b[0].shape[1] for b in segments], epochs=epochs(n, steps)
        )
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        w = hybrid._fit(METHOD, segments, init, device, width=width, schedule=rng)
        seconds.append(perf_counter() - start)
        peak.append(torch.cuda.max_memory_allocated() if device == "cuda" else 0)
        ids.append(digest(w))
        methods[key] = w
        row.update({f"{key}/{k}": v for k, v in w.items()})
        print(init, key, round(seconds[-1], 3), ids[-1], flush=True)
    row.update(seconds=np.array(seconds), peak=np.array(peak), weights=np.array(ids))
    outcome = dataset.evaluate(methods, init, device, proposer=extra)
    for k in ("selected", "best"):
        row[k] = np.stack([outcome[choice][k] for choice in ("baseline", *labels())])
    print(init, "selected", row["selected"].mean(1), flush=True)
    return row


def all_fits(device):
    data = [run(i, device) for i in SEEDS]
    return {
        "seeds": np.array(SEEDS),
        "cells": np.array(CELLS),
        "device": np.array(device),
        **{k: np.stack([r[k] for r in data]) for k in data[0]},
    }


def validate(data):
    if data["seeds"].tolist() != list(SEEDS) or not np.array_equal(data["cells"], CELLS):
        raise ValueError("Changed hybrid scale allocation")
    if len(set(data["source"])) != len(SEEDS):
        raise ValueError("Missing or repeated source data")
    if any(v.dtype.kind in "if" and not np.isfinite(v).all() for v in data.values()):
        raise ValueError("Nonfinite hybrid scale values")
    for key in ("best", "selected"):
        if data[key].shape != (len(SEEDS), len(CELLS) + 1, hybrid_pilot.ROWS):
            raise ValueError("Incomplete scale outcomes")
    if np.any(data["selected"] > data["best"]):
        raise ValueError("Excess selected reward")
    for name, length in (("seconds", len(CELLS)), ("peak", len(CELLS)), ("prep", len(SIZES))):
        if data[name].shape != (len(SEEDS), length) or np.any(data[name] < 0):
            raise ValueError("Missing training costs")
    ref = hybrid_pilot.read()
    for j, init in enumerate(SEEDS):
        for k, v in identity(init).items():
            if not np.array_equal(v, data[k][j]):
                raise ValueError("Different base model, subset or update schedule")
        for key in ("selected", "best"):
            np.testing.assert_array_equal(data[key][j, 0], ref[key][hybrid_pilot.FITS.index(init), 0])
        for z, (key, (width, _, _)) in enumerate(zip(labels(), CELLS, strict=True)):
            shape = {**hybrid._init(0, 14, 40, width=width), "mean": np.zeros(40), "scale": np.zeros(40)}
            w = {k: data[f"{key}/{k}"][j] for k in shape}
            if (
                any(w[k].shape != shape[k].shape for k in shape)
                or (w["scale"] < 0.01).any()
                or digest(w) != data["weights"][j, z]
            ):
                raise ValueError("Invalid scaled checkpoint")


def numeric_digest(data):
    return digest({k: v for k, v in data.items() if k not in ("prep", "seconds", "peak")})


def read():
    with np.load(ARCHIVE, allow_pickle=False) as raw:
        data = dict(raw)
    validate(data)
    return data


def contrasts():
    """Yield the registered pairs as (question, greater, lesser), preserving every fit."""
    for w in WIDTHS:
        yield f"More data at width {w}, 8 passes", (w, 32768, 1024), (w, 8192, 256)
    for w, t in product(WIDTHS, STEPS):
        yield f"More data at width {w}, {t:,} updates", (w, 32768, t), (w, 8192, t)
    for n, t in product(SIZES, STEPS):
        yield f"Wider at {n:,} states, {t:,} updates", (72, n, t), (24, n, t)
    for w, n in product(WIDTHS, SIZES):
        yield f"More updates at width {w}, {n:,} states", (w, n, 1024), (w, n, 256)


def effects(data):
    result = []
    mean = data["selected"].mean(2)
    best = data["best"].mean(2)
    for title, hi, lo in contrasts():
        a, b = 1 + CELLS.index(hi), 1 + CELLS.index(lo)
        result.append((title, mean[:, a] - mean[:, b], best[:, a] - best[:, b]))
    return result


def report(data):
    mean = data["selected"].mean(2)
    best = data["best"].mean(2)
    rows = []
    for i, (w, n, t) in enumerate(CELLS):
        x = mean[:, 1 + i]
        y = best[:, 1 + i]
        rows.append(
            (
                w,
                f"{n:,}",
                f"{t:,}",
                epochs(n, t),
                f"{x.mean():.6f}",
                f"{(x - mean[:, 0]).mean():+.6f}",
                f"{y.mean():.6f}",
                f"{(y - x).mean():.6f}",
                f"{np.median(data['seconds'][:, i]):.2f}",
                f"{data['peak'][:, i].max() / 2**20:.1f}",
            )
        )
    paired = []
    for title, delta, available in effects(data):
        paired.append(
            (
                title,
                *(f"{v:+.6f}" for v in delta),
                f"{delta.mean():+.6f}",
                int(sum(delta > 0)),
                f"{available.mean():+.6f}",
            )
        )
    return (
        "\n\n".join(
            (
                MARKER,
                (
                    f"Rank with its existing sampler scored {mean[:, 0].mean():.6f} selected and {best[:, 0].mean():.6f} best available. "
                    "Gain is selected reward minus this baseline. Missed is best available minus selected within each model’s own menu. "
                    "Times are median seconds per fit under concurrent load. Peak MiB is the largest allocated GPU memory across the four runs. "
                    "Neither includes generating the training data or evaluating the controllers."
                ),
                hybrid_pilot.table(
                    [
                        "Width",
                        "States",
                        "Updates",
                        "Passes",
                        "Selected",
                        "Gain",
                        "Best",
                        "Missed",
                        "Seconds",
                        "Peak MiB",
                    ],
                    rows,
                ),
                "### Paired changes",
                (
                    "Every column for a seed is the selected reward difference on the same 4,096 states. "
                    "Positive means that increasing the named quantity improved the score. Wins count positive seed differences. "
                    "The last column reports the mean change in the best available return on the menu."
                ),
                hybrid_pilot.table(["Change", *SEEDS, "Mean", "Wins", "Best change"], paired),
                "### What the comparison can establish",
                (
                    "At eight passes, increasing the data from 8,192 to 32,768 histories helped both widths on all four fits. "
                    "At 1,024 matched updates the gains were larger, again on all four fits. At 256 matched updates the gains were smaller "
                    "and less consistent. Training four times longer on the smaller sample hurt width 24 every time. "
                    "That pattern is consistent with overfitting, though this comparison alone cannot establish the cause."
                ),
                (
                    "The highest average selected reward came from the main study's recipe with 24 units per hidden layer, "
                    "32,768 histories and 1,024 updates. "
                    "At this budget, increasing width reduced selected reward on all four fits despite raising the average best "
                    "available return slightly. A better option on the menu helps only if the scorer can identify it. "
                    "Four generated-world fits and a fixed training recipe cannot determine scaling behavior on other bodies "
                    "or at much larger budgets."
                ),
                "### Cost and replay",
                (
                    "Feature preparation and score approximation ran once per data size per seed, taking a median of "
                    f"{np.median(data['prep'][:, 0]):.3f} s for the small set and {np.median(data['prep'][:, 1]):.3f} s for the full set. "
                    "The table above includes optimization, transfer to GPU and saving weights back to CPU memory. "
                    "Actual time depends on machine load. The [archive](data/hybrid-scale.npz) contains all 32 learned parameter sets, "
                    "their fingerprints, the source and nested subset identities, batch and noise digests, fit costs and every "
                    "selected and best return. Row zero of the method axis is the unchanged Rank baseline. The remaining rows "
                    "follow the stored width, size and update triples."
                ),
                (
                    "The [reader](../../lab/continual/proposals/hybrid_scale.py) regenerates the data-selection indices and batch "
                    "schedule, checks frozen and learned model identities, compares the baseline against the [pilot](hybrid.md) "
                    "and recomputes these tables without a GPU or training cache. The [tests](../../lab/tests/test_proposals_hybrid_scale.py) "
                    "also compare the [direct study's archive](data/direct-scale.npz) to confirm matching source data, "
                    "selected rows, batches, noise and baseline outcomes."
                ),
                f"Numerical replay digest `{numeric_digest(data)}`.",
                (
                    "```sh\nexport OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.\n"
                    ".venv/bin/python -W error -m lab.continual.proposals.hybrid_scale --check\n"
                    ".venv/bin/python -W error -m unittest lab.tests.test_proposals_hybrid_scale\n```"
                ),
                (
                    "To rerun on the same GPU stack, use the commands below. The comparison excludes elapsed time and memory. "
                    "To publish a replacement archive after inspection, use `--run` in place of `--compare`, then use `--publish` to rebuild these tables."
                ),
                (
                    "```sh\ngpu=lab/.cache/r7/env/bin/python\nr=lab.continual.proposals\n"
                    '"$gpu" -W error -m "$r.dataset" --inits {1001..1004} --splits train --resume\n'
                    '"$gpu" -W error -m "$r.hybrid_scale" --compare\n```'
                ),
            )
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("run", "compare", "publish", "check"):
        modes.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.run or args.compare:
        data = all_fits(args.device)
        validate(data)
        if args.compare:
            if numeric_digest(data) != numeric_digest(read()):
                raise ValueError("Rerun changed numerical results")
        else:
            tmp = ARCHIVE.with_suffix(".part")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, **data)
            tmp.replace(ARCHIVE)
    else:
        data = read()
        note = NOTE.read_text()
        text = note.split(MARKER)[0].rstrip() + "\n\n" + report(data)
        if args.publish:
            NOTE.write_text(text)
        elif note != text:
            raise ValueError("Stale scaling tables")
    print("Validated hybrid scale", numeric_digest(data))


if __name__ == "__main__":
    main()
