"""Keep the first 64 ticks intact, then make every midpoint available or deny all of them."""

import argparse
from itertools import product

import numpy as np

from . import archive, cohort, refit
from . import practice_length as length

ROOT = cohort.FOLDER / "later-readings"
FITS = length.FITS
CASES = refit.ORIGINAL
AFTER = ("always", "once")
ORDER = tuple(product(CASES, AFTER))


def path(i):
    if i not in FITS:
        raise ValueError("Unregistered fit")
    return ROOT / f"{i}.npz"


def identity(i, originals):
    return {
        "fit": i,
        "cases": CASES,
        "conditions": AFTER,
        "steps": length.EDGES,
        "tape": str(originals[CASES[0]]["tape"]),
        "sources": [archive.digest(length.path(k, i)) for k in CASES],
    }


def idle(i, original):
    import torch

    k = CASES[0]
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        rows = []
        for env, recipe, _, _, digest in length.worlds(refit.schedule(k, i), length.identity(k, i), extended=True):
            state = env.start()
            scores = []
            u = torch.zeros_like(env.u)
            for t in range(recipe.steps):
                state, score = env.step(state, u, t)
                scores.append(score)
            rows.append(length.bins(torch.stack(scores).numpy(), 1))
    if digest != str(original["tape"]):
        raise ValueError("Idle control saw different worlds")
    return np.stack(rows)


def original(i):
    rows = {k: length.read(k, i) for k in CASES}
    for key in ("tape", "drifting", "stabilize"):
        if not np.array_equal(rows[CASES[0]][key], rows[CASES[1]][key]):
            raise ValueError("The original controllers need paired worlds")
    return rows


def check(data, originals):
    base = originals[CASES[0]]
    zero = data["idle"]
    if zero.shape != base["reward"].shape or not np.isfinite(zero).all() or (np.abs(zero) > 1).any():
        raise ValueError("Invalid no-command control")
    for field in length.FIELDS:
        if data[field].shape != (len(ORDER), *zero.shape):
            raise ValueError("Incomplete intervention records")
    for j, (k, mode) in enumerate(ORDER):
        row = {f: data[f][j] for f in length.FIELDS}
        length.check({**originals[k], **row})
        for f in length.FIELDS:
            if not np.array_equal(row[f][..., 0], originals[k][f][..., 0]):
                raise ValueError("The intervention changed the training-length prefix")
        if not np.all(row["requests"][..., 1:] == (mode == "always")):
            raise ValueError("A later reading deviated from the prescribed schedule")


def read(i):
    originals = original(i)
    info = identity(i, originals)
    with np.load(path(i), allow_pickle=False) as saved:
        if set(saved) != {*info, *length.FIELDS, "idle"} or any(
            not np.array_equal(saved[k], v) for k, v in info.items()
        ):
            raise ValueError("Changed age, schedule, tape or controller")
        data = {k: saved[k] for k in (*length.FIELDS, "idle")}
    check(data, originals)
    return data


def collect(i, *, resume, replay):
    dest = path(i)
    if replay:
        expected = read(i)
    elif dest.exists():
        if not resume:
            raise FileExistsError(dest)
        read(i)
        return
    originals = original(i)
    rows = []
    for k, mode in ORDER:
        row = length.measure(k, i, after=mode)
        if any(not np.array_equal(row[f], originals[k][f]) for f in ("tape", "drifting", "stabilize")):
            raise ValueError("Intervention lost the original worlds")
        rows.append(row)
    data = {f: np.stack([r[f] for r in rows]) for f in length.FIELDS}
    data["idle"] = idle(i, originals[CASES[0]])
    check(data, originals)
    if replay:
        for k, v in data.items():
            np.testing.assert_array_equal(v, expected[k])
    else:
        archive.output(dest, **identity(i, originals), **data)
        read(i)
    print("Replayed" if replay else "Measured", dest.name, flush=True)


def validate():
    files = {path(i) for i in FITS}
    if set(ROOT.rglob("*.npz")) != files:
        raise ValueError("Missing or unexpected post-prefix interventions")
    for i in FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def summarize(originals, visits):
    def describe(data):
        return {g: row["reward"] for g, row in length.describe(data, fields=("reward",)).items()}

    result = {"idle": describe([{**o[CASES[0]], "reward": v["idle"]} for o, v in zip(originals, visits, strict=True)])}
    for k in CASES:
        result[k] = {"requested": describe([o[k] for o in originals])}
        for mode in AFTER:
            j = ORDER.index((k, mode))
            result[k][mode] = describe(
                [{**o[k], "reward": v["reward"][j]} for o, v in zip(originals, visits, strict=True)]
            )
    return result


def summary():
    return summarize([original(i) for i in FITS], [read(i) for i in FITS])


def results(study):
    from .tables import number, table

    rows = []
    labels = {"all": "All worlds", "stationary": "No continuous drift", "stabilize": "Stabilization"}
    for g, name in labels.items():
        for k in CASES:
            base = study[k]["requested"][g]
            info = [name, length.LABELS[k], number(study["idle"][g]["late"], 5), number(base["late"], 5)]
            for mode in AFTER:
                other = study[k][mode][g]
                diff = np.array(other["blocks"]["late"]) - np.array(base["blocks"]["late"])
                info.extend((number(other["late"], 5), number(diff.mean(), 5), f"{(diff > 0).sum()}/{len(diff)}"))
            rows.append(info)
    return (
        "\n\n".join(
            [
                "# Would later readings change the result?",
                "[Diagnostic design](practice-length-design.md) · [Original visits](practice-length.md) · [Longer training](exposure.md)",
                "Both versions use their own learned requests for 2.56 seconds. Then Always takes every midpoint and Once suppresses them all. Requested continues the original policy. Idle sends zero from the start. We measure the final ten seconds of a 20-second visit, before call costs. Each difference and win count compares that schedule to Requested.",
                table("Worlds|Training|Idle|Requested|Always|Change|Wins|Once|Change|Wins", rows),
                "The first six paired visits motivated this diagnostic. The intervention changes the evidence, amount of computation, feedback timing and options to revise a command together. A gain under Always indicates that the full package helps in those worlds. It does not show which individual readings were worth buying. A passive body often starts near the target in stabilization worlds. The idle control measures how hard it is to stay there without sending commands.",
            ]
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    for i in args.fits:
        collect(i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
