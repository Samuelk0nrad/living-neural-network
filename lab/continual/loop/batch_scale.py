"""One-fit, fixed-parent test of sample count, optimizer steps and gradient limits."""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from . import (
    archive,
    cohort,
    coverage,
    development,
    guard_groups,
    guards,
    policy,
    preference,
)
from . import coverage_curves as curves

FIT = curves.FIT
ROOT = cohort.FOLDER / "batch-scale"
FILE = ROOT / "visits.npz"
# Rows per update, updates, starting rate, local derivative bound, global gradient norm limit.
DESIGNS = {
    "equal_ticks": (1024, 80, 0.0007, 4.0, 0.5),
    "equal_scaled": (1024, 80, 0.0007 * math.sqrt(1024 / 80), 4.0, 0.5),
    "wide": (1024, 1024, 0.0007, 4.0, 0.5),
    "high_rate": (1024, 1024, 0.0021, 4.0, 0.5),
    "loose": (80, 1024, 0.0007, 16.0, 0.5),
    "wide_loose": (1024, 1024, 0.0007, 16.0, 0.5),
    "scaled_clip": (1024, 1024, 0.0007, 4.0, 0.5 * math.sqrt(80 / 1024)),
    "medium_clip": (320, 1024, 0.0007, 4.0, 0.25),
    "medium": (320, 1024, 0.0004, 4.0, 0.5),
    "medium_scaled": (320, 1024, 0.0004 * math.sqrt(320 / 80), 4.0, 0.5),
    "wide_gentle": (1024, 1024, 0.0004, 4.0, 0.5),
    "long_run": (80, 16384, 0.0004, 4.0, 0.5),
}
MILESTONES = {f"step_{n}": n for n in (1024, 2048, 4096, 8192)}
TRAJECTORY = (*MILESTONES, "long_run")
ENDPOINTS = ("gentle", "extended", "long_run")
CASES = ("parent", "gpu_lag", "gentle", "extended", *(k for k in DESIGNS if k != "long_run"), *TRAJECTORY)
# The 1,024-step Gentle endpoint precedes per-layout recording. Milestones
# share a single stream of optimizer records with their final checkpoint.
CLIPPED = ("gpu_lag", "extended", *DESIGNS)
NAMES = {
    "parent": "Long Changing",
    "gpu_lag": "Lag",
    "gentle": "Gentle",
    "extended": "Extended",
    "equal_ticks": "1,024 rows, equal ticks",
    "equal_scaled": "1,024 rows, equal ticks and scaled rate",
    "wide": "1,024 rows",
    "high_rate": "1,024 rows, high rate",
    "loose": "80 rows, loose bound",
    "wide_loose": "1,024 rows, loose bound",
    "scaled_clip": "1,024 rows, scaled clip",
    "medium_clip": "320 rows, scaled clip",
    "medium": "320 rows, lower rate",
    "medium_scaled": "320 rows, scaled rate",
    "wide_gentle": "1,024 rows, lower rate",
    **{k: f"Step {n:,} of 16,384" for k, n in MILESTONES.items()},
    "long_run": "16,384 updates",
}
REPORT = 16


def schedule(case):
    if case not in CASES:
        raise ValueError("Unregistered sample count")
    if case in MILESTONES:
        return schedule("long_run")
    if case not in DESIGNS:
        return coverage.schedule(case, FIT)
    b, n, rate, local, _ = DESIGNS[case]
    return replace(coverage.schedule("gpu_lag", FIT), batch=b, updates=n, lr=rate, bound=local)


def limit(case):
    return DESIGNS[case][-1] if case in DESIGNS else 0.5


def setting(case):
    return coverage.setting("extended" if case in TRAJECTORY else "lag")


def path(case):
    schedule(case)
    if case in DESIGNS or case in MILESTONES:
        return ROOT / "models" / f"{case}-{FIT}.npz"
    return coverage.path(case, FIT)


def folder(case):
    if case in MILESTONES:
        return folder("long_run")
    if case in DESIGNS:
        return cohort.TRAIN / f"batch-scale-{case}-{FIT}"
    return coverage.folder(case, FIT)


def interval(case):
    if case in TRAJECTORY:
        return coverage.REPORT
    return REPORT if case in DESIGNS else coverage.REPORT


def model(case, *, file=None):
    if case not in DESIGNS and case not in MILESTONES:
        if case not in CASES or file is not None:
            raise ValueError("Use the registered comparison files")
        return coverage.model(case, FIT)
    cfg = schedule(case)
    step = MILESTONES.get(case, cfg.updates)
    every = interval(case)
    net, info = policy.load(file or path(case))
    history = np.asarray(info["history"])
    src = {
        "seed": FIT,
        "step": coverage.schedule("parent", FIT).updates,
        "sha256": archive.digest(path("parent")),
        "coverage": setting(case),
        "threads": 1,
        "execution": coverage.EXECUTION,
    }
    if limit(case) != 0.5:
        src["norm_limit"] = limit(case)
    if (
        info["recipe"] != asdict(cfg)
        or info["step"] != step
        or info.get("source") != src
        or net.count != 101640
        or history.shape != (step // every, 9)
        or not np.isfinite(history).all()
        or not np.array_equal(history[:, 0], np.arange(every, step + 1, every))
    ):
        raise ValueError("Mismatched batch size, clipping, parent or endpoint")
    return net


def fit(case, *, resume):
    if case not in DESIGNS:
        raise ValueError("Only the additional batch sizes use this training path")
    import torch

    from . import train

    if not FILE.exists():
        # Already trained control files may predate the optional recording.
        # Check both before spending any compute on additional schedules.
        for k in ("gpu_lag", "extended"):
            model(k)
            validate_limits(limits(k), k, policy.load(path(k))[1]["history"])
    cfg = schedule(case)
    model("parent")
    work, dest = folder(case), path(case)
    if not resume and (work.exists() or dest.exists()):
        raise FileExistsError(dest)
    if not dest.exists():
        torch.set_num_threads(1)
        torch.set_flush_denormal(True)
        train.fit(
            cfg,
            work,
            device="cuda",
            graph=True,
            report=interval(case),
            initial=path("parent"),
            resume=resume,
            record_clipping=True,
            coverage=setting(case),
            record_limits=True,
            norm_limit=limit(case),
        )
        torch.cuda.empty_cache()
        last = work / f"step-{cfg.updates}.npz"
        model(case, file=last)
        development.copy_once(last, dest)
    model(case)
    if not FILE.exists():
        validate_limits(limits(case), case, policy.load(dest)[1]["history"])
    if case == "long_run":
        for key, step in MILESTONES.items():
            if not path(key).exists():
                source = work / f"step-{step}.npz"
                model(key, file=source)
                development.copy_once(source, path(key))
            model(key)
    print("Verified sample count", case, flush=True)


def validate_limits(data, case, history):
    n, every = schedule(case).updates, interval(case)
    if data.shape != (n, 2) or data.dtype != np.float32 or not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Invalid norm or multiplier")
    norm, multiplier = data.T
    np.testing.assert_allclose(multiplier, np.minimum(limit(case) / (norm + 1e-6), 1), rtol=2e-6, atol=1e-8)
    means = np.stack((norm, multiplier < 1, multiplier), 1).reshape(n // every, every, 3).mean(1, dtype=np.float64)
    np.testing.assert_allclose(means, np.asarray(history)[:, 6:9], rtol=2e-6, atol=1e-8)


def limits(case):
    n, every = schedule(case).updates, interval(case)
    return np.concatenate(
        [np.load(folder(case) / f"norms-{end}.npy", allow_pickle=False) for end in range(every, n + 1, every)]
    )


def metadata():
    return {
        "fit": FIT,
        "cases": CASES,
        "weights": [archive.digest(path(k)) for k in CASES],
        "bodies": curves.BODIES,
        "delays": archive.DELAYS,
        "starts": curves.STARTS,
        "fields": curves.FIELDS,
        "threshold": curves.rover_history.LIMIT,
        "adaptation": curves.STARTS.ravel(),
        "motor": guards.SWITCH,
        "families": guards.ring.FAMILIES,
        "feedback": preference.FEEDBACK,
        "windows": preference.WINDOWS,
        "limits": [limit(k) for k in CLIPPED],
        "clip_cases": CLIPPED,
        "steps": [MILESTONES.get(k, schedule(k).updates) for k in CASES[1:]],
        "norm_fields": ["unclipped", "multiplier"],
    }


def check(data):
    meta = metadata()
    keys = {"values", "tracker", "goals", *meta, *("norms_" + k for k in CLIPPED)}
    if set(data) != keys or any(not np.array_equal(data[k], v) for k, v in meta.items()):
        raise ValueError("Sample-count inventory, inputs or sources changed")
    curves.check(data["values"], CASES)
    n = len(CASES)
    for k, shape in (("tracker", (n, curves.STARTS.size, 4)), ("goals", (n, curves.STARTS.size, 4, 2, 3))):
        x = data[k]
        if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all() or (np.abs(x) > 1.00001).any():
            raise ValueError("Unexpected reversal data")
    if not np.array_equal(data["goals"][..., 0, 0], data["goals"][..., 1, 0]):
        raise ValueError("Changed the pre-reversal history")
    for k in CLIPPED:
        validate_limits(data["norms_" + k], k, policy.load(path(k))[1]["history"])
    final = policy.load(path("long_run"))[1]["history"]
    for k, step in MILESTONES.items():
        if policy.load(path(k))[1]["history"] != final[: step // interval(k)]:
            raise ValueError("Intermediate file has a different training history")


def read():
    with np.load(FILE, allow_pickle=False) as raw:
        data = dict(raw)
    check(data)
    return data


def _adapt(args):
    net, name = args
    seeds = curves.STARTS.ravel().tolist()
    if name is None:
        return guard_groups._switched(net, seeds, "tracker")
    return guard_groups._reversed(net, seeds, name)


def collect(jobs, *, replay):
    if jobs < 1:
        raise ValueError("Expected a worker")
    if not replay and FILE.exists():
        raise FileExistsError(FILE)
    old = read() if replay else None
    data = metadata()
    values, motors, goals = [], [], []
    with ProcessPoolExecutor(jobs) as pool:
        for case in CASES:
            net = model(case)
            tasks = (
                (net, body, seeds.tolist(), d)
                for body, d, seeds in product(curves.BODIES, archive.DELAYS, curves.STARTS)
            )
            rows = np.stack(list(pool.map(curves._job, tasks))).reshape(len(curves.BODIES), 2, 24, len(curves.FIELDS))
            tracker, *reversal = pool.map(_adapt, ((net, name) for name in (None, *guards.ring.FAMILIES)))
            values.append(rows)
            motors.append(tracker)
            goals.append(np.stack(reversal, axis=1))
            if case in CLIPPED:
                key = "norms_" + case
                # These are optimizer records, not quantities inferred during a visit.
                data[key] = old[key] if replay else limits(case)
            print("Replayed" if replay else "Measured", "sample count", case, flush=True)
    data.update(values=np.stack(values), tracker=np.stack(motors), goals=np.stack(goals))
    check(data)
    if replay:
        for k in ("values", "tracker", "goals"):
            np.testing.assert_array_equal(data[k], old[k])
    else:
        archive.output(FILE, **data)


def validate():
    inventory = {FILE, *(path(k) for k in (*DESIGNS, *MILESTONES))}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Different sample-count archive")
    for k in CASES:
        model(k)
    data = read()
    original = curves.read()
    for k, step in (("parent", 0), ("extended", 4096)):
        np.testing.assert_array_equal(data["values"][CASES.index(k)], original[curves.ROWS.index((k, step))])
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def clip_summary(case, norms):
    cfg = schedule(case)
    layouts = cfg.batches()
    slots = ["Rig" if j % 8 < 4 else f"Ordinary {s}×{m}" for j, (s, m, _) in enumerate(layouts)]
    labels = np.tile(slots, cfg.updates // len(slots))
    if len(labels) != len(norms):
        raise ValueError("Missing optimization steps")
    result = {}
    for layout in dict.fromkeys(slots):
        n, m = norms[labels == layout].T.astype(np.float64)
        result[layout] = {
            "count": int(n.size),
            "norm": float(n.mean()),
            "clipped": float((m < 1).mean()),
            "multiplier": float(m.mean()),
            "after": float((n * m).mean()),
        }
    return result


def flight_budget(new, reference):
    """Resample starts, preserving pairs of delays and controllers."""
    if new.shape != reference.shape or new.shape != (2, 24):
        raise ValueError("Each flight file must have two delays and 24 matched starts")
    diff = new.mean(axis=0) - reference.mean(axis=0)
    idx = np.random.default_rng(1281600).integers(24, size=(20000, 24))
    low, high = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
    return {"gain": float(diff.mean()), "low": float(low), "high": float(high), "by_start": diff.tolist()}


def summary():
    d = read()
    rows = {}
    for j, k in enumerate(CASES):
        v = d["values"][j]
        t, g = d["tracker"][j], d["goals"][j]
        row = {
            "flight": v[0, ..., 0].mean(-1).tolist(),
            "clear": (v[0, ..., 3] == 0).sum(-1).tolist(),
            "crashes": v[0, ..., 3].sum(-1).astype(int).tolist(),
            "other": float(v[1:, ..., 0].mean()),
            "bodies": {name: float(b[..., 0].mean()) for name, b in zip(curves.BODIES, v, strict=True)},
            "motor": dict(zip(guards.SWITCH, t.mean(0).tolist(), strict=True)),
            "hidden": float(g[..., 0, -1].mean()),
            "earlier": float(g[..., 1, -1].mean()),
            "first_eight": {
                "motor": dict(zip(guards.SWITCH, t[:8].mean(0).tolist(), strict=True)),
                "hidden": float(g[:8, ..., 0, -1].mean()),
                "earlier": float(g[:8, ..., 1, -1].mean()),
            },
        }
        if k != "parent":
            cfg = schedule(k)
            step = MILESTONES.get(k, cfg.updates)
            row.update(
                batch=cfg.batch,
                steps=step,
                lr=cfg.lr,
                bound=cfg.bound,
                limit=limit(k),
                ticks=cfg.batch * cfg.steps * step,
            )
        if k in CLIPPED:
            row["clips"] = clip_summary(k, d["norms_" + k])
        if k in (*TRAJECTORY, *ENDPOINTS):
            scores = d["values"][:, 0, ..., 0]
            row["vs_extended"] = flight_budget(scores[j], scores[CASES.index("extended")])
            row["vs_gentle"] = flight_budget(scores[j], scores[CASES.index("gentle")])
            if k in ("step_8192", "long_run"):
                previous = TRAJECTORY[TRAJECTORY.index(k) - 1]
                row["vs_" + previous] = flight_budget(scores[j], scores[CASES.index(previous)])
        rows[k] = row
    return rows


def results(rows):
    from .tables import label, number, table

    def pair(values):
        return " / ".join(map(str, values))

    def air(k, row):
        flight = pair(number(v) for v in row["flight"])
        return (
            NAMES[k],
            flight,
            pair(row["clear"]),
            pair(row["crashes"]),
            number(row["other"]),
            number(row["bodies"]["rover"]),
            number(row["motor"]["early"]),
            number(row["motor"]["steady_early"]),
            number(row["hidden"]),
        )

    def difference(a, b):
        x, y = rows[a], rows[b]
        return (
            NAMES[a] + " − " + NAMES[b],
            *(number(m - n) for m, n in zip(x["flight"], y["flight"], strict=True)),
            number(x["other"] - y["other"]),
            number(x["motor"]["early"] - y["motor"]["early"]),
            number(x["hidden"] - y["hidden"]),
        )

    def progress(a, b):
        effect = rows[a]["vs_" + b]
        return (
            NAMES[a] + " − " + NAMES[b],
            *(number(effect[k]) for k in ("gain", "low", "high")),
            *(number(rows[a][k] - rows[b][k]) for k in ("other", "hidden")),
        )

    gain = rows["long_run"]["vs_extended"]["gain"]
    threshold = "cleared" if gain > 0.10 else "did not clear"
    return (
        "\n\n".join(
            [
                "# How many experiences should one update combine?",
                "[Sampling plan and prior studies](device-design.md) · [Physical practice](coverage-design.md) · [Transfer](refinement-design.md)",
                "## Three completed training budgets",
                f"The 16,384-update file changed mean flight reward by {number(gain)} relative to Extended. It {threshold} the descriptive +0.10 threshold set before this longer run. This comparison uses one parent and 24 familiar starts.",
                table(
                    "Full cosine|Updates|Flight 0 / 40 ms|Clear of 24|Crashes|Other ten|Rover|Inverted|Steady|Goal",
                    [(NAMES[k], rows[k]["steps"], *air(k, rows[k])[1:]) for k in ENDPOINTS],
                ),
                "All three runs start at the same rate and end at the bottom of their own schedule. The interval below resamples the 24 start indices 20,000 times, with both delays kept together. It cannot measure variation across training runs.",
                table(
                    "Comparison|Mean flight change|Low 2.5%|High 97.5%|Other ten|Goal",
                    [
                        progress("extended", "gentle"),
                        progress("long_run", "extended"),
                        progress("long_run", "gentle"),
                        progress("step_4096", "extended"),
                    ],
                ),
                "## Five points on one longer run",
                "The intermediate files still have a higher learning rate. The last row of the previous table isolates the schedule difference at 4,096 updates. We kept every listed point regardless of score.",
                table(
                    "Within the long run|Mean flight change|Low 2.5%|High 97.5%|Other ten|Goal",
                    [progress("step_8192", "step_4096"), progress("long_run", "step_8192")],
                ),
                table(
                    "Checkpoint|Flight 0 / 40 ms|Clear of 24|Crashes|Other ten|Rover|Inverted|Steady|Goal",
                    [air(k, rows[k]) for k in TRAJECTORY],
                ),
                "## Batch size and clipping",
                "This exploratory check uses one parent, fit 1240, with 24 development starts. All training arms use a GPU and the same 101,640 parameters. Positive reward changes favor the first row in a comparison. The first four comparisons match total simulated ticks. The others hold optimizer steps fixed. The sealed test has its own fixed list of controllers.",
                table(
                    "Paired change|Flight 0 ms|Flight 40 ms|Other ten|Tracker after switch|New goal",
                    [
                        difference(a, b)
                        for a, b in (
                            ("equal_ticks", "gpu_lag"),
                            ("equal_scaled", "gpu_lag"),
                            ("medium", "extended"),
                            ("medium_scaled", "extended"),
                            ("equal_scaled", "equal_ticks"),
                            ("medium_scaled", "medium"),
                            ("medium", "gentle"),
                            ("wide_gentle", "gentle"),
                            ("wide", "wide_gentle"),
                            ("wide", "gpu_lag"),
                            ("high_rate", "wide"),
                            ("scaled_clip", "wide"),
                            ("loose", "gpu_lag"),
                            ("wide_loose", "wide"),
                            ("medium_clip", "gpu_lag"),
                        )
                    ],
                ),
                "The scaled rates multiply the reference rate by the square root of the batch-size ratio. The 320-row scaled-clip comparison also changes the norm threshold. The 1,024-row high-rate arm is a stress test. The additional ticks are different simulated events. Group size also changes the optimizer trajectory.",
                "## Actual visits",
                "Flight columns give 0 / 40 ms. A clear visit lasts all 20 seconds without a crash. Every column uses 24 starts. The ten other bodies include the rover. Tracker reward covers the first two seconds after a motor inversion or the same time with stable motors. Goal reward uses ten seconds of truthful feedback after a hidden goal changes.",
                table(
                    "Practice|Flight|Clear of 24|Crashes|Other ten|Rover|Inverted|Steady|Goal",
                    [air(k, rows[k]) for k in CASES],
                ),
                "## How much did the extra starts change the answer?",
                "The original eight starts are the first third of the 24. Both sets use identical controllers and the same scoring windows.",
                table(
                    "Practice|Inverted 8|Inverted 24|Steady 8|Steady 24|Goal 8|Goal 24",
                    [
                        (
                            NAMES[k],
                            *(
                                number(u["motor"][field])
                                for field in ("early", "steady_early")
                                for u in (r["first_eight"], r)
                            ),
                            number(r["first_eight"]["hidden"]),
                            number(r["hidden"]),
                        )
                        for k, r in rows.items()
                    ],
                ),
                "## Every other body",
                table(
                    "Practice|" + "|".join(label(b) for b in curves.BODIES[1:]),
                    [(NAMES[k], *(number(rows[k]["bodies"][b]) for b in curves.BODIES[1:])) for k in CASES],
                ),
                "## What reached the optimizer?",
                "Ticks include both types of practice. Local bounds apply to individual derivatives before the parameter gradients are assembled. Global clipping limits the norm of the complete gradient before the AdamW moment update.",
                table(
                    "Practice|Rows|Updates|Ticks|Rate|Local bound|Global limit",
                    [
                        (
                            NAMES[k],
                            r["batch"],
                            r["steps"],
                            r["ticks"],
                            f"{r['lr']:.7f}",
                            r["bound"],
                            number(r["limit"], 5),
                        )
                        for k, r in rows.items()
                        if k != "parent"
                    ],
                ),
                "Each entry below is a mean over the indicated layout. We estimate the norm after global clipping by multiplying each recorded norm by its reconstructed multiplier before averaging. The longer run has one record for all 16,384 updates. Gentle predates per-layout records.",
                table(
                    "Practice|Layout|Updates|Norm|Clipped share|Mean multiplier|After clipping",
                    [
                        (
                            NAMES[k],
                            name,
                            stats["count"],
                            *(number(stats[f], 5) for f in ("norm", "clipped", "multiplier", "after")),
                        )
                        for k, r in rows.items()
                        for name, stats in r.get("clips", {}).items()
                    ],
                ),
            ]
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("train", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--cases", nargs="+", choices=DESIGNS, default=tuple(DESIGNS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.train:
        if len(set(args.cases)) != len(args.cases):
            parser.error("Choose distinct cases")
        for k in args.cases:
            fit(k, resume=args.resume)
    else:
        if args.resume or tuple(args.cases) != tuple(DESIGNS):
            parser.error("Measure all arms together")
        collect(args.jobs, replay=args.replay)


if __name__ == "__main__":
    main()
