"""Train request probabilities from measured depth differences. Deployment still uses Metered's cell."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np

from . import archive, cohort, consequence, development, statistics
from . import private_timing as timing

ROOT = cohort.FOLDER / "depth-return"
SEED = 121103
CLOCKS = {"measured": "depth_return", "reassigned": "depth_exchange"}
CASES = ("metered", *CLOCKS)
LABELS = {
    "measured": "Measured",
    "reassigned": "Reassigned",
    "metered": "Metered",
    "exchanged": "Matched exchanges",
    "shuffled": "Shuffled",
    "even": "Even spacing",
    "age": "Matched age",
    "none": "Zero calls",
    "one": "One call",
    "two": "Two calls",
    "practice": "Practice",
    "parent": "Parent",
}


def starts(i):
    start = 1050000 + cohort.FITS.index(i) * cohort.LIVES
    return tuple(range(start, start + cohort.LIVES))


def path(key, i):
    if i not in cohort.FITS or key not in CASES:
        raise ValueError("Unregistered depth training")
    return timing.path(i) if key == "metered" else ROOT / "models" / f"{key}-{i}.npz"


def folder(key, i):
    return cohort.TRAIN / f"depth-return-{key}-{i}"


def trial(key, i):
    path(key, i)
    return ROOT / "trials" / f"{key}-{i}.npz"


def schedule(key, i):
    cfg = timing.schedule(i)
    return replace(cfg, clock=CLOCKS[key])


def model(key, i, *, file=None):
    if key == "metered":
        return timing.model(i, file=file)
    return timing.checked_model(i, schedule(key, i), file or path(key, i))


def fit(key, i, *, resume):
    if key not in CLOCKS:
        raise ValueError("Metered must come from the original timing study")
    dest, cache = path(key, i), folder(key, i)
    if resume and dest.is_file():
        model(key, i)
        return
    if not resume and (dest.exists() or cache.exists()):
        raise FileExistsError("Use --resume to validate existing depth files")
    timing.parent(i)
    cfg = schedule(key, i)
    src = cache / f"step-{cfg.updates}.npz"
    if not src.is_file():
        import torch

        from . import train

        train.fit(cfg, cache, report=consequence.REPORT, initial=timing.FIRST.path("parent", i), resume=resume)
        torch.cuda.empty_cache()
    model(key, i, file=src)
    development.copy_once(src, dest)
    model(key, i)
    print("Verified depth training", key, i, flush=True)


def identity(key, i):
    meta = timing.identity(i)
    del meta["metered"]
    return dict(meta, starts=starts(i), seed=SEED, subject=key, checkpoint=archive.digest(path(key, i)))


def check(key, i, rows):
    meta = identity(key, i)
    if set(rows) != set(meta) | {"counts", "values"} or any(not np.array_equal(rows[k], v) for k, v in meta.items()):
        raise ValueError("Wrong depth continuation, simulation or timing controls")
    timing.check_visits(i, rows["counts"], rows["values"], seeds=starts(i), randomization=SEED)


def read(key, i):
    model(key, i)
    consequence.model(timing.FIRST, "practice", i)
    with np.load(trial(key, i), allow_pickle=False) as data:
        rows = dict(data)
    check(key, i, rows)
    return rows


def run(args):
    key, i, body, delay, replay = args
    nets = {"metered": model(key, i)}
    for k in timing.REFERENCES:
        nets[k] = consequence.model(timing.FIRST, k, i)
    return timing.visit(i, body, delay, nets, replay=replay, seeds=starts(i), randomization=SEED)


def collect(pool, key, i, *, resume, replay):
    dest = trial(key, i)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(key, i)
        return
    previous = read(key, i) if replay else None
    data = identity(key, i)
    jobs = product([key], [i], archive.BODIES, archive.DELAYS, [replay])
    for field, items in zip(("values", "counts"), zip(*pool.map(run, jobs), strict=True), strict=True):
        arr = np.stack(items)
        data[field] = arr.reshape(len(archive.BODIES), len(archive.DELAYS), *arr.shape[1:])
    check(key, i, data)
    if replay:
        for field in ("values", "counts"):
            np.testing.assert_array_equal(data[field], previous[field])
    else:
        archive.output(dest, **data)
    print("Replayed" if replay else "Measured", "depth", key, i, flush=True)


def validate():
    inventory = set()
    for key, i in product(CASES, cohort.FITS):
        read(key, i)
        inventory.add(trial(key, i))
        if key in CLOCKS:
            inventory.add(path(key, i))
    if inventory != set(ROOT.rglob("*.npz")):
        raise ValueError("Missing or unexpected depth training or timing files")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(cases):
    if set(cases) != set(CASES):
        raise ValueError("Expected the three matched depth training histories")
    subjects = {}
    for key in CASES:
        v, c = cases[key]
        for ref in timing.REFERENCES:
            j = timing.ARMS.index(ref)
            np.testing.assert_array_equal(v[:, :, :, j], cases["metered"][0][:, :, :, j])
        data = timing.summarize(v, c)
        records = data["records"]
        records["requested"] = records.pop("metered")
        subjects[key] = {"records": records, "exchange": data["exchange"]}
    primary = subjects["measured"]["records"]
    controls = {
        **{key: subjects[key]["records"]["requested"] for key in ("metered", "reassigned")},
        **{key: primary[key] for key in timing.PRIMARY},
    }

    def blocks(row, group):
        return [row[group]["blocks"][str(i)]["net"] for i in cohort.FITS]

    def difference(group):
        return {
            k: statistics.effect(blocks(primary["requested"], group), blocks(v, group)) for k, v in controls.items()
        }

    return {
        "cases": subjects,
        "tests": statistics.family(difference("main")),
        "transfer": difference("transfer"),
        "without": {
            group: statistics.effect(blocks(primary["none"], group), blocks(primary["practice"], group))
            for group in ("main", "transfer")
        },
    }


def summary():
    cases = {}
    for key in CASES:
        rows = [read(key, i) for i in cohort.FITS]
        cases[key] = tuple(np.stack([row[k] for row in rows]) for k in ("values", "counts"))
    return summarize(cases)


def results(study):
    text = [
        "# Can measured outcomes teach when to compute?",
        "",
        "[Registered comparison](depth-return-design.md) · [Gradient diagnosis](depth-audit.md) · [Earlier timing test](private-timing.md)",
        "",
        "These twelve paired runs keep the network and every real 40 ms packet fixed in timing. A silent update writes memory after sending a command. Net reward deducts 0.0025 per update per packet. The seven main bodies and four additional bodies receive separate scores.",
        "",
        "## Did the gradient help?",
        "",
        "Each row subtracts the named comparison from Measured's own requests. Fixed depths and matched exchanges use exactly its weights. Metered and Reassigned have their own learned requests. Practice received the same driving experience without silent updates.",
        "",
        "| Comparison | Net difference | 95% interval | Better / 12 | Adjusted p | Pass | Extra bodies, difference |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, d in study["tests"].items():
        text.append(
            f"| {LABELS[key]} | {d['gain']:+.5f} | [{d['low']:+.5f}, {d['high']:+.5f}] | {d['positive']} | {d['adjusted']:.5f} | {'Yes' if d['passed'] else 'No'} | {study['transfer'][key]['gain']:+.5f} |"
        )
    text.extend(
        ["", "The seven tests share a multiplicity correction. Transfer and the following checks are descriptive.", ""]
    )
    for group, title in (("main", "Seven main bodies"), ("transfer", "Four additional bodies")):
        delta = study["without"][group]
        text.extend(
            [
                f"## {title}",
                "",
                f"With all private updates disabled, Measured minus Practice was {delta['gain']:+.5f} with a 95% interval of [{delta['low']:+.5f}, {delta['high']:+.5f}].",
                "",
                "| Training | Schedule | Updates per packet | Physical | Net | Net, 0 ms lag | Net, 40 ms lag | Failures per visit |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for method in CASES:
            collection = study["cases"][method]
            for k in ("requested", "exchanged", "shuffled", "even", "age", "none", "one", "two", "practice", "parent"):
                if method != "measured" and k in timing.REFERENCES:
                    continue
                q = collection["records"][k][group]
                name = "Requested" if k == "requested" else LABELS[k]
                training = LABELS[method] if k not in timing.REFERENCES else LABELS[k]
                text.append(
                    f"| {training} | {name if k not in timing.REFERENCES else 'Zero calls'} | {q['calls']:.4f} | {q['mean']:+.5f} | {q['net']:+.5f} | {q['delays']['0']['net']:+.5f} | {q['delays']['40']['net']:+.5f} | {q['failures']:.3f} |"
                )
        text.extend(
            [
                "",
                "The three exchanges kept each visit’s count histogram and each instant’s distribution of counts. The fraction of entries moved was "
                + ", ".join(f"{LABELS[k]} {study['cases'][k]['exchange'][group]['changed']:.1%}" for k in CASES)
                + ".",
                "",
            ]
        )
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("train", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=cohort.FITS)
    parser.add_argument("--cases", nargs="+", choices=CASES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    cases = args.cases or (tuple(CLOCKS) if args.train else CASES)
    if (
        args.jobs < 1
        or args.replay
        and args.resume
        or len(set(args.fits)) != len(args.fits)
        or len(set(cases)) != len(cases)
        or args.train
        and "metered" in cases
    ):
        parser.error("Use positive jobs, distinct fits and methods and --resume only with training or evaluation")
    if args.train:
        for i, k in product(args.fits, cases):
            fit(k, i, resume=args.resume)
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            for i, k in product(args.fits, cases):
                collect(pool, k, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
