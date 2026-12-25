"""Test training duration, network width and sustained forecasting in paired recurrent controllers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product

import numpy as np

from ..adaptation import results
from . import (
    archive,
    cohort,
    confidence,
    development,
    drive,
    effects,
    policy,
    post,
    pretraining,
    retention,
    statistics,
    streaming,
)

FITS = tuple(range(1240, 1248))
PRIMARY = ("baseline", "longer", "wider", "retain")
CASES = (*PRIMARY, "expanded")
STAGES = ("physics", "goals", "online")
ROOT = cohort.FOLDER / "capacity"
REPORT = 512
HORIZONS = (40, 160)
PHASES = ("physics", "goals")
MOTION_GROUPS = (1, 7, 40)


def schedule(case, i, stage):
    """Match the actual online cohort, including its 80-life batches."""
    # The duration follow-up trains four more Long parents. Its files live
    # outside this study and its extra seeds never enter our eight-block tests.
    training_ids = cohort.FITS if case == "longer" else FITS
    if case not in CASES or i not in training_ids or stage not in STAGES:
        raise ValueError("Unregistered scaling trial")
    cfg = post.schedule(i) if stage == "online" else pretraining.schedule(i)
    if case in ("longer", "expanded"):
        cfg = replace(cfg, pretrain=4 * cfg.pretrain, updates=4 * cfg.updates)
    if case in ("wider", "expanded"):
        cfg = replace(cfg, width=256)
    if case == "retain" and stage == "goals":
        # Reuse the exact prediction checkpoint. Training starts with a new
        # optimizer and the same goal stream as the original two-stage run.
        return replace(cfg, pretrain=0, auxiliary=0.065, compare=1, replay=1, local=4)
    return cfg


def step(case, i, stage):
    cfg = schedule(case, i, stage)
    return cfg.pretrain if stage == "physics" else cfg.pretrain + cfg.updates


def path(case, i, stage):
    point = step(case, i, stage)
    if case == "longer" and i not in FITS:
        return cohort.FOLDER / "duration" / "parents" / f"longer-{i}-{stage}.npz"
    if case == "baseline" or (case == "retain" and stage == "physics"):
        return post.path("physics", i) if stage == "online" else pretraining.files(i, point)
    return ROOT / "models" / f"{case}-{i}-{stage}.npz"


def parent(case, stage):
    if stage == "online":
        return "goals"
    if case == "retain" and stage == "goals":
        return "physics"
    return None


def model(case, i, stage, *, file=None):
    """Verify provenance at the training boundary as well as on portable replay."""
    cfg = schedule(case, i, stage)
    target = step(case, i, stage)
    prior = parent(case, stage)
    source = None
    if prior:
        source = {"sha256": archive.digest(path(case, i, prior)), "seed": i, "step": step(case, i, prior)}
    net, info = policy.load(file or path(case, i, stage))
    rows = np.asarray(info["history"])
    if (
        info["recipe"] != asdict(cfg)
        or info["step"] != target
        or info.get("source") != source
        or rows.shape != (target // REPORT, 7)
        or not np.isfinite(rows).all()
        or not np.array_equal(rows[:, 0], np.arange(REPORT, target + 1, REPORT))
    ):
        raise ValueError("Wrong scaling schedule, checkpoint or predecessor")
    if stage == "goals" and cfg.pretrain:
        # All except Retain train both stages in one call. Keep the matching
        # prediction-only snapshot even though it has no separate source.
        _, start = policy.load(path(case, i, "physics"))
        if start["history"] != info["history"][: cfg.pretrain // REPORT]:
            raise ValueError("Physics and goal checkpoints have different training histories")
    return net


def fit(case, i, *, resume):
    """Only new stages are trained. Goal and physics files share one run for B and C."""
    for phase in ("goals", "online"):
        stages = ("physics", "goals") if phase == "goals" else ("online",)
        outputs = {s: path(case, i, s) for s in stages}
        if case == "baseline" or resume and all(p.is_file() for p in outputs.values()):
            for s in stages:
                model(case, i, s)
            continue
        if not resume and outputs[phase].exists():
            raise ValueError(f"Existing checkpoint at {outputs[phase]}. Use --resume to validate and reuse it.")
        prior = parent(case, phase)
        initial = None
        if prior:
            model(case, i, prior)
            initial = path(case, i, prior)
        folder = cohort.TRAIN / f"capacity-{case}-{i}-{phase}"
        if not resume and folder.exists():
            raise ValueError(f"Existing training directory at {folder}. Use --resume.")
        expected = {s: folder / f"step-{step(case, i, s)}.npz" for s in stages if s != prior}
        if not all(p.is_file() for p in expected.values()):
            import torch

            from . import train

            train.fit(schedule(case, i, phase), folder, report=REPORT, initial=initial, resume=resume)
            torch.cuda.empty_cache()
        for s, src in expected.items():
            model(case, i, s, file=src)
            development.copy_once(src, outputs[s])
            model(case, i, s)
        print(f"Verified scaling {case} {i} {phase}", flush=True)


def seeds(i):
    first = 470000 + cohort.LIVES * FITS.index(i)
    return list(range(first, first + cohort.LIVES))


def cable_seed(i):
    return 471000 + 1000 * FITS.index(i)


def trial(case, i):
    return ROOT / "trials" / f"{case}-{i}.npz"


def metadata(case, i):
    return {
        "case": case,
        "fit": i,
        "stages": STAGES,
        "sources": [archive.digest(path(case, i, s)) for s in STAGES],
        "baseline": archive.digest(path("baseline", i, "online")),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "starts": seeds(i),
        "goal_fields": archive.RESULTS,
        "online_fields": streaming.FIELDS,
        "main": streaming.MAIN,
        "checks": confidence.CHECKS,
        "candidates": effects.ACTIONS,
        "times_ms": effects.TIMES,
        "belief_fields": ("win", "point", "previous", "absolute_error"),
        "sensor_fields": effects.SENSOR_FIELDS,
        "common_fields": ("error", "estimated"),
        "cable_seed": cable_seed(i),
        "cable_count": retention.N,
        "motion_fields": retention.PRED_FIELDS,
        "motion_stages": PHASES,
        "motion_groups": MOTION_GROUPS,
    }


def _visit(args):
    """Use a separate full-rate trajectory to audit the private fork measurements."""
    cases, i, b, d = args
    starts = seeds(i)
    nets = {k: model(k, i, "online") for k in cases}
    schedule = np.full((250, len(starts)), 2, np.uint8)
    if b in streaming.MAIN:
        anchor = nets.get("baseline") or model("baseline", i, "online")
        base = effects.audit(anchor, b, starts, d, readers=tuple(nets.values()), sensor_test=True)
    records = {}
    for j, (case, net) in enumerate(nets.items()):
        goals = drive.group(model(case, i, "goals"), b, starts, d)
        online, calls = streaming.rollout(net, b, starts, d, schedule=schedule)
        if not np.array_equal(calls, schedule):
            raise ValueError("Wrong number of physical opportunities")
        row = {"goals": goals, "online": online}
        if b in streaming.MAIN:
            actual = base if case == "baseline" else effects.audit(net, b, starts, d, sensor_test=True)
            np.testing.assert_allclose(online[:, 0], actual[0], atol=2e-12, rtol=0.0)
            np.testing.assert_array_equal(online[:, 3], actual[1])
            row.update(
                belief=actual[2],
                forecast=actual[3],
                trace=actual[4],
                sensor=actual[5],
                common=base[6][j],
                common_sensor=base[7][j],
                common_trace=base[4],
            )
        records[case] = row
    return records


def _motion(args):
    case, i = args
    return np.stack([retention.prediction(model(case, i, s), cable_seed(i)) for s in PHASES])


def shapes():
    fixed = (len(archive.BODIES), len(archive.DELAYS), cohort.LIVES)
    queries = (len(streaming.MAIN), *fixed[1:], len(confidence.CHECKS))
    commands = (*queries, effects.ACTIONS)
    trace = (*commands, len(effects.TIMES))
    return {
        "goals": (*fixed, len(archive.RESULTS)),
        "online": (*fixed, len(streaming.FIELDS)),
        "motion": (len(PHASES), len(MOTION_GROUPS), retention.N, len(retention.PRED_FIELDS)),
        "belief": (*queries, 4),
        "forecast": commands,
        "trace": trace,
        "sensor": (*queries, len(effects.SENSOR_FIELDS)),
        "common": commands,
        "common_sensor": (*queries, 2),
        "common_trace": trace,
    }


def check(case, i, data):
    meta = metadata(case, i)
    dims = shapes()
    if set(data) != meta.keys() | dims.keys() or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in meta.items()
    ):
        raise ValueError("Different scaling sources, layouts or trials")
    for k, shape in dims.items():
        values = data[k]
        dtype = np.float32 if k in ("forecast", "common") else np.float64
        if values.shape != shape or values.dtype != dtype or not np.isfinite(values).all():
            raise ValueError(f"Invalid scaling array {k}")
    for a in (data["goals"], data["online"]):
        if (
            (abs(a[..., :3]) > 1.00001).any()
            or (a[..., 3:] < 0).any()
            or (a[..., 3] % 1).any()
            or (a[..., 4] > 1.00001).any()
        ):
            raise ValueError("Invalid physical rewards, failures or power")
    online = data["online"]
    if (online[..., 5] != 2).any() or (online[..., 6] > 1.0).any() or (online[..., 7] > 2.00001).any():
        raise ValueError("Unexpected call schedule or motor values")
    cable = data["motion"]
    # Fixed random commands and bodies give identical baselines at both stages.
    fixed = cable[..., [1, 2, 4, 6]]
    if (cable[..., :6] < 0).any() or (abs(cable[..., 6]) > 1.00001).any() or not np.array_equal(fixed[0], fixed[1]):
        raise ValueError("Mismatched cable challenge")
    for trace in (data["trace"], data["common_trace"]):
        delayed = trace[:, archive.DELAYS.index(40), ..., 0]
        if (abs(trace) > 1.00001).any() or (delayed != delayed[..., :1]).any():
            raise ValueError("Impossible causal effect before a delayed command arrives")
    belief, sensor, common = data["belief"], data["sensor"], data["common_sensor"]
    if (
        (belief[..., 0] < 0).any()
        or (belief[..., 0] > 1).any()
        or (belief[..., 3] < 0).any()
        or (sensor[..., :2] < 0).any()
        or (abs(sensor[..., 2:]) > 1.00001).any()
        or (common[..., 0] < 0).any()
        or (abs(common[..., 1]) > 1.00001).any()
    ):
        raise ValueError("Invalid probability, error or sensor effect")
    if case == "baseline" and not (
        np.array_equal(data["trace"], data["common_trace"])
        and np.array_equal(data["forecast"], data["common"])
        and np.array_equal(sensor[..., [0, 2]], common)
    ):
        raise ValueError("Baseline forecast changed on its own forced history")


def read(case, i):
    with np.load(trial(case, i), allow_pickle=False) as raw:
        data = dict(raw)
    check(case, i, data)
    return {k: data[k] for k in shapes()}


def _verify_files(case, i):
    for stage in STAGES:
        model(case, i, stage)


def evaluate(cases, fits, jobs, *, resume, replay):
    """Publish a complete fit at a time. Replay uses a fresh pool and never writes an archive."""
    with ProcessPoolExecutor(jobs) as pool:
        for i in fits:
            _verify_files("baseline", i)
            todo = []
            for case in cases:
                _verify_files(case, i)
                if replay or resume and trial(case, i).exists():
                    read(case, i)
                    if not replay:
                        continue
                elif trial(case, i).exists():
                    raise ValueError(f"Existing trial {case} {i}. Use --resume or --replay.")
                todo.append(case)
            if not todo:
                continue
            print("Measuring", i, *todo, flush=True)
            native = list(product(archive.BODIES, archive.DELAYS))
            visits = list(pool.map(_visit, [(todo, i, b, d) for b, d in native]))
            motion = pool.map(_motion, [(case, i) for case in todo])
            for case, prediction in zip(todo, motion, strict=True):
                data = metadata(case, i)
                data["motion"] = prediction
                for k, shape in shapes().items():
                    if k != "motion":
                        data[k] = np.stack([visit[case][k] for visit in visits if k in visit[case]]).reshape(shape)
                check(case, i, data)
                if replay:
                    for k, saved in read(case, i).items():
                        np.testing.assert_allclose(
                            data[k], saved, rtol=0, atol=1e-8, equal_nan=False, err_msg=f"{case} {i} {k}"
                        )
                else:
                    archive.output(trial(case, i), **data)
                    read(case, i)
                print("Verified" if replay else "Recorded", i, case, flush=True)


def _all_data():
    by_case = {k: [] for k in CASES}
    for i in FITS:
        for case in CASES:
            _verify_files(case, i)
            row = read(case, i)
            by_case[case].append(row)
            base = by_case["baseline"][-1]
            fixed = [1, 2, 4, 6]
            if (
                not np.array_equal(row["common_trace"], base["trace"])
                or not np.array_equal(row["motion"][..., fixed], base["motion"][..., fixed])
                or case == "retain"
                and not np.array_equal(row["motion"][0], base["motion"][0])
            ):
                raise ValueError("Unmatched physical starts, actions or baseline files")
    return {k: {field: np.stack([r[field] for r in rows]) for field in shapes()} for k, rows in by_case.items()}


def validate():
    """Return file identities for the report. The shared baseline stays in the original model directory."""
    _all_data()
    files = {path(k, i, s) for k, i, s in product(CASES, FITS, STAGES)}
    files.update(trial(k, i) for k, i in product(CASES, FITS))
    if {p for p in files if ROOT in p.parents} != set(ROOT.rglob("*.npz")):
        raise ValueError("Check the scaling file inventory")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def _scores(records, case):
    a = np.asarray(records[case]["blocks"], float)
    if a.shape != (len(FITS),) or not np.isfinite(a).all():
        raise ValueError("Expected paired scores for every scaling block")
    return a


def _family(changes):
    """Keep the original family and the exploratory interaction family separate."""
    draws = results.resample(FITS, 12009)
    tests = {}
    for case, change in changes.items():
        if not np.isfinite(change).all():
            raise ValueError("Expected paired scores for every scaling block")
        wins, losses = int((change > 0).sum()), int((change < 0).sum())
        low, high = np.quantile(change[draws].mean(1), (0.025, 0.975))
        tests[case] = {
            "gain": float(change.mean()),
            "low": float(low),
            "high": float(high),
            "positive": wins,
            "negative": losses,
            "p": results.sign_test(wins, losses),
            "blocks": change.tolist(),
        }
    adjusted = results.holm({k: r["p"] for k, r in tests.items()})
    for k, row in tests.items():
        row["adjusted"] = adjusted[k]
        row["passed"] = row["gain"] > 0 and row["low"] > 0 and adjusted[k] < 0.05
    return tests


def comparisons(records):
    """The three original contrasts stay fixed as new arms become available."""
    baseline = _scores(records, "baseline")
    return _family({case: _scores(records, case) - baseline for case in PRIMARY[1:]})


def interactions(records):
    """Subtract inside each training block before resampling the eight differences."""
    a, b, c, x = (_scores(records, k) for k in ("baseline", "longer", "wider", "expanded"))
    return _family({"experience": x - c, "width": x - b, "interaction": (x - c) - (b - a)})


def prediction(values):
    """The three retained windows contain different numbers of observations."""
    scores = np.average(values, axis=2, weights=MOTION_GROUPS).mean(2)
    return {
        label: {
            **dict(zip(retention.PRED_FIELDS, scores[:, j].mean(0).tolist(), strict=True)),
            "blocks": scores[:, j, 0].tolist(),
        }
        for j, label in enumerate(PHASES)
    }


def interventions(row, baseline):
    report = {}
    for j, d in enumerate(archive.DELAYS):

        def select(item, field, lag=j):
            data = item[field][:, :, lag]
            # Each rate baseline leaves out one start at fixed fit and body.
            return data.reshape(-1, *data.shape[2:])

        own = select(row, "belief")
        common = select(baseline, "belief")
        tests = {}
        for horizon in HORIZONS:
            n = horizon // 40
            scores = select(row, "trace")[..., :n].mean(-1)
            matched = select(row, "common_trace")[..., :n].mean(-1)
            audit = effects.metrics(own, select(row, "forecast"), scores)
            fixed = effects.metrics(common, select(row, "common"), matched)
            audit["common"] = {
                k: fixed[k] for k in ("effect", "estimate", "mae", "without", "ordering", "alternatives")
            }
            # A large gap contributes more to pooled weighted ordering. Also
            # preserve each fit's separate estimate so the spread stays visible.
            for record, tracker, forecast, trace in (
                (audit, row, "forecast", "trace"),
                (audit["common"], baseline, "common", "common_trace"),
            ):
                record["weighted_by_fit"] = [
                    effects.metrics(b, f, t[..., :n].mean(-1))["ordering"]["weighted"]
                    for b, f, t in zip(
                        tracker["belief"][:, :, j], row[forecast][:, :, j], row[trace][:, :, j], strict=True
                    )
                ]
            tests[str(horizon)] = audit
        report[str(d)] = {
            "tests": tests,
            "sensor": dict(zip(effects.SENSOR_FIELDS, select(row, "sensor").mean((0, 1, 2)).tolist(), strict=True)),
            "common_sensor": dict(
                zip(("error", "estimated"), select(row, "common_sensor").mean((0, 1, 2)).tolist(), strict=True)
            ),
            "error_by_fit": {k: row[k][:, :, j, ..., 0].mean((1, 2, 3)).tolist() for k in ("sensor", "common_sensor")},
        }
    return report


def summary():
    rows = _all_data()
    records = {k: statistics.summary(r["online"]) for k, r in rows.items()}
    return {
        "fits": list(FITS),
        "starts": [seeds(i) for i in FITS],
        "parameters": {k: model(k, FITS[0], "online").count for k in CASES},
        "records": records,
        "goals": {k: statistics.summary(r["goals"]) for k, r in rows.items()},
        "tests": comparisons(records),
        "interactions": interactions(records),
        "prediction": {k: prediction(r["motion"]) for k, r in rows.items()},
        "interventions": {k: interventions(r, rows["baseline"]) for k, r in rows.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--train", action="store_true")
    action.add_argument("--evaluate", action="store_true")
    action.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=list(FITS))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1 or any(len(set(xs)) != len(xs) for xs in (args.fits, args.cases)):
        parser.error("Use a positive job count and unique scaling cases and training seeds")
    if args.train:
        for i, case in product(args.fits, args.cases):
            fit(case, i, resume=args.resume)
    else:
        evaluate(args.cases, args.fits, args.jobs, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
