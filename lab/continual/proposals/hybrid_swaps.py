"""Average every two-row offset while holding the final Rank scorer and its menu probes fixed."""

import argparse

import numpy as np

from ..trust.generate import digest
from . import dataset, policy, spec
from . import hybrid_pilot as pilot

ARCHIVE = spec.DATA / "hybrid-swaps.npz"
CONDITIONS = ("history", "probes")
GROUP = dataset.SPLITS["dev"][0]
SHIFTS = tuple(range(0, GROUP, 2))
STAT = ("selected", "best")


def extra(case, weights, history, commands, probes, forecasts, scores, noise):
    condition, shift = case.split("-")
    if len(history) != GROUP or condition not in CONDITIONS or int(shift) not in SHIFTS:
        raise ValueError("Invalid reassignment group or shift")
    inputs = (history, commands, probes, forecasts, scores)
    shifted = (0, 1) if condition == "history" else (2, 3, 4)
    modified = [np.roll(v, int(shift), axis=0) if j in shifted else v for j, v in enumerate(inputs)]
    return policy.extra(pilot.CHOSEN, weights, *modified, noise)


def compare(data, j, device):
    init = pilot.FITS[j]
    w = {k.split("/")[1]: v[j, pilot.TRAIN.index(pilot.CHOSEN)] for k, v in data.items() if k.startswith("weights/")}
    methods = {f"{kind}-{offset}": w for kind in CONDITIONS for offset in SHIFTS}
    outcome = dataset.evaluate(methods, init, device, proposer=extra)
    baseline = outcome["baseline"]
    for field in STAT:
        np.testing.assert_array_equal(baseline[field], data[field][j, 0])
    result = np.stack(
        [
            np.stack([np.stack([outcome[f"{kind}-{offset}"][field] for field in STAT]) for offset in SHIFTS])
            for kind in CONDITIONS
        ]
    )
    for k, kind in enumerate(CONDITIONS):
        for f, field in enumerate(STAT):
            for ix, name in enumerate((pilot.CHOSEN, f"swap-{kind}")):
                np.testing.assert_array_equal(result[k, ix, f], data[field][j, pilot.METHODS.index(name)])
    print(init, "checked all pair-preserving shifts", flush=True)
    return result.reshape(len(CONDITIONS), len(SHIFTS), len(STAT), -1, GROUP).mean(-1)


def collect(data, device):
    return {
        "values": np.stack([compare(data, j, device) for j in range(len(pilot.FITS))]),
        "source": np.array(pilot.numeric_digest(data)),
        "conditions": np.array(CONDITIONS),
        "shifts": np.array(SHIFTS),
        "stats": np.array(STAT),
    }


def validate(row, data):
    if (
        str(row["source"]) != pilot.numeric_digest(data)
        or tuple(row["conditions"]) != CONDITIONS
        or tuple(row["shifts"]) != SHIFTS
        or tuple(row["stats"]) != STAT
    ):
        raise ValueError("Wrong pilot inputs or offsets")
    v = row["values"]
    if (
        v.shape != (len(pilot.FITS), len(CONDITIONS), len(SHIFTS), len(STAT), pilot.ROWS // GROUP)
        or not np.isfinite(v).all()
    ):
        raise ValueError("Incorrect reassignment coverage")
    if (v[:, :, :, 0] > v[:, :, :, 1] + 1e-12).any():
        raise ValueError("Selected return exceeds best")
    for k, kind in enumerate(CONDITIONS):
        for f, field in enumerate(STAT):
            for ix, name in enumerate((pilot.CHOSEN, f"swap-{kind}")):
                expected = data[field][:, pilot.METHODS.index(name)].reshape(len(pilot.FITS), -1, GROUP).mean(-1)
                np.testing.assert_allclose(v[:, k, ix, f], expected, atol=1e-13, rtol=0)


def read(data):
    with np.load(ARCHIVE, allow_pickle=False) as raw:
        row = dict(raw)
    validate(row, data)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    for mode in ("run", "compare", "check"):
        modes.add_argument("--" + mode, action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    base = pilot.read()
    if args.check:
        row = read(base)
    else:
        row = collect(base, args.device)
        validate(row, base)
        if args.compare:
            if digest(row) != digest(read(base)):
                raise ValueError("Reassignment digest changed")
        else:
            tmp = ARCHIVE.with_suffix(".part")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream, **row)
            tmp.replace(ARCHIVE)
    print("Validated all pair-preserving shifts", digest(row))
