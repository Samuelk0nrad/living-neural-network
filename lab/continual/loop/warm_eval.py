"""Paired CPU measurements of a recurrent warm-up, with one shared physical intervention tape."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product

import numpy as np

from . import (
    archive,
    cohort,
    confidence,
    drive,
    effects,
    followthrough,
    retention,
    statistics,
    streaming,
    warmup,
)

CASES, FITS, STAGES = warmup.CASES, warmup.FITS, warmup.STAGES
TRIALS = warmup.ROOT / "trials"
ANCHOR = ("sequential", "online")
READERS = (("sequential", "physics"), *product(CASES, STAGES[1:]))
AGES = (1, 7, 40)
HORIZONS = (40, 160)
CALLS = ("once", "state", "private")
PRIMARY = (("freeze", "joint"), ("rehearse", "joint_rehearse"))
SHARED_PREFIXES = (("freeze", "rehearse"), ("joint", "joint_rehearse"))
SECONDARY = (
    ("ramp", "joint"),
    ("joint", "sequential"),
    ("rehearse", "freeze"),
    ("joint_rehearse", "joint"),
    ("rehearse", "joint"),
)


def starts(i):
    first = 1140000 + cohort.LIVES * FITS.index(i)
    return list(range(first, first + cohort.LIVES))


def cable_seed(i):
    return 1150000 + 1000 * FITS.index(i)


def trial(i):
    if i not in FITS:
        raise ValueError("Unregistered warm-up fit")
    return TRIALS / f"{i}.npz"


def metadata(i):
    if archive.BODIES[: len(streaming.MAIN)] != streaming.MAIN:
        raise ValueError("Expected the main bodies before the transfer bodies")
    return {
        "fit": i,
        "cases": CASES,
        "readers": READERS,
        "sources": [archive.digest(warmup.path(k, i, s)) for k, s in READERS],
        "anchor": ANCHOR,
        "starts": starts(i),
        "bodies": archive.BODIES,
        "main": streaming.MAIN,
        "delays": archive.DELAYS,
        "windows": followthrough.WINDOWS,
        "goal_fields": archive.RESULTS,
        "online_fields": streaming.FIELDS,
        "call_controls": CALLS,
        "checks": confidence.CHECKS,
        "actions": effects.ACTIONS,
        "times_ms": effects.TIMES,
        "belief_fields": ("win", "point", "previous", "absolute_error"),
        "cable_seed": cable_seed(i),
        "cable_count": retention.N,
        "cable_fields": retention.PRED_FIELDS,
        "age_counts": AGES,
    }


@lru_cache(maxsize=1)
def _models(i):
    """Reuse the 19 validated checkpoints within one CPU worker and fit."""
    return {(k, stage): warmup.model(k, i, stage) for k, stage in READERS}


def _motion(job):
    i, reader = job
    return retention.prediction(_models(i)[reader], cable_seed(i), count=retention.N, duration=sum(AGES))


def _twice(job, *, state_only=False):
    net, seeds, body, delay = job
    schedule = np.full((followthrough.WINDOWS, len(seeds)), 2, np.uint8)
    values, calls = streaming.rollout(
        net,
        body,
        seeds,
        delay,
        length=len(schedule),
        schedule=schedule,
        evidence="repeat" if state_only else "fresh",
        keep="state" if state_only else "both",
    )
    if not np.array_equal(calls, schedule):
        raise ValueError("Missed a scheduled recurrent call")
    return values


def _control(job):
    i, k, body, delay = job
    nets, seeds = _models(i), starts(i)
    result = {
        stage: drive.group(nets[k, stage], body, seeds, delay, length=followthrough.WINDOWS)
        for stage in ("warm", "goals")
    }
    visit = nets[k, "online"], seeds, body, delay
    if body in streaming.MAIN:
        result["once"], result["private"], result["online"] = followthrough.visit(visit)
        result["state"] = _twice(visit, state_only=True)
    else:
        result["online"] = _twice(visit)
    return result


def _audit(job):
    i, body, delay = job
    nets = _models(i)
    reward, failures, belief, forecast, trace, common = effects.audit(
        nets[ANCHOR],
        body,
        starts(i),
        delay,
        readers=tuple(nets.values()),
        checks=confidence.CHECKS,
        length=followthrough.WINDOWS,
    )
    # Every reader sees the sent history. Even its own forced copy must
    # reproduce the acting reader exactly, before considering any rankings.
    np.testing.assert_array_equal(common[READERS.index(ANCHOR)], forecast)
    return reward, failures, belief, trace, common


def shapes():
    fixed = len(archive.BODIES), len(archive.DELAYS), cohort.LIVES
    main = len(streaming.MAIN), *fixed[1:]
    queries = *main, len(confidence.CHECKS)
    goals = len(CASES), *fixed, len(archive.RESULTS)
    return {
        "warm": goals,
        "goals": goals,
        "online": (len(CASES), *fixed, len(streaming.FIELDS)),
        **{k: (len(CASES), *main, len(streaming.FIELDS)) for k in CALLS},
        "motion": (len(READERS), len(AGES), retention.N, len(retention.PRED_FIELDS)),
        "belief": (*queries, 4),
        "trace": (*queries, effects.ACTIONS, len(effects.TIMES)),
        "forecast": (len(READERS), *queries, effects.ACTIONS),
    }


def check(data, expected):
    dims = shapes()
    if set(data) != expected.keys() | dims.keys() or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in expected.items()
    ):
        raise ValueError("Different warm-up checkpoints, starts or measurement design")
    for k, shape in dims.items():
        a = data[k]
        dtype = np.float32 if k == "forecast" else np.float64
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"Invalid warm-up array {k}")
    for k in ("warm", "goals", "online", *CALLS):
        a = data[k]
        if (
            (abs(a[..., :3]) > 1.00001).any()
            or (a[..., 3:] < 0).any()
            or (a[..., 3] % 1).any()
            or (a[..., 4] > 1.00001).any()
        ):
            raise ValueError(f"Invalid physical reward, failure count or power for {k}")
        if k in ("online", *CALLS) and (
            (a[..., 5] != (1 if k == "once" else 2)).any()
            or (a[..., 6] > 1).any()
            or (a[..., 7] > (0 if k in ("once", "state") else 2)).any()
        ):
            raise ValueError(f"Invalid recurrent calls or motor revisions for {k}")
    motion = data["motion"]
    # Physical baselines and rewards depend only on the common random tape.
    fixed = motion[..., [1, 2, 4, 6]]
    if (motion[..., :6] < 0).any() or (abs(motion[..., 6]) > 1.00001).any() or (fixed != fixed[:1]).any():
        raise ValueError("Invalid cable errors or unmatched histories")
    # Rehearsal starts after this checkpoint. The frozen prefix changes
    # only the motor row, which has no input to a forced-history forecast.
    for k, other in SHARED_PREFIXES:
        if not np.array_equal(data["warm"][CASES.index(k)], data["warm"][CASES.index(other)]):
            raise ValueError("Different physical outcomes on a shared warm-up prefix")
    for k, other in (*SHARED_PREFIXES, ("freeze", None)):
        left = READERS.index((k, "warm"))
        right = READERS.index((other, "warm")) if other else 0
        if any(not np.array_equal(data[name][left], data[name][right]) for name in ("motion", "forecast")):
            raise ValueError("A shared or motor-only prefix changed a forced-history forecast")
    belief, trace = data["belief"], data["trace"]
    delayed = trace[:, archive.DELAYS.index(40), ..., 0]
    if (
        (belief[..., 0] < 0).any()
        or (belief[..., 0] > 1).any()
        or (abs(belief[..., 2]) > 1.00001).any()
        or (belief[..., 3] < 0).any()
        or (abs(trace) > 1.00001).any()
        or (delayed != delayed[..., :1]).any()
    ):
        raise ValueError("Invalid anchor belief or action effect before motor arrival")


def read(i):
    with np.load(trial(i), allow_pickle=False) as raw:
        data = dict(raw)
    check(data, metadata(i))
    return {k: data[k] for k in shapes()}


def _measure(pool, i):
    dims = shapes()
    probes = pool.map(_audit, product([i], streaming.MAIN, archive.DELAYS))
    cables = pool.map(_motion, product([i], READERS))
    # Interleave arms at each body to keep expensive simulations distributed.
    visits = list(
        pool.map(
            _control,
            ((i, k, b, d) for b, d, k in product(archive.BODIES, archive.DELAYS, CASES)),
        )
    )
    data = {"motion": np.stack(list(cables))}
    for k in ("warm", "goals", "online", *CALLS):
        packed = np.stack([r[k] for r in visits if k in r])
        data[k] = packed.reshape(-1, len(CASES), *packed.shape[1:]).swapaxes(0, 1).reshape(dims[k])
    reward, failures, belief, trace, forecasts = zip(*probes, strict=True)
    online = data["online"][CASES.index(ANCHOR[0]), statistics.MAIN]
    # The unbranched rollout repeats interval means per physical tick. Its
    # reduction order differs from the audit's mean over 500 packets.
    np.testing.assert_allclose(np.stack(reward).reshape(online.shape[:-1]), online[..., 0], rtol=0, atol=2e-12)
    np.testing.assert_array_equal(np.stack(failures).reshape(online.shape[:-1]), online[..., 3])
    data["belief"] = np.stack(belief).reshape(dims["belief"])
    data["trace"] = np.stack(trace).reshape(dims["trace"])
    data["forecast"] = np.stack(forecasts, 1).reshape(dims["forecast"])
    return data


def evaluate(fits, jobs, *, resume, replay):
    if jobs < 1 or not fits or len(set(fits)) != len(fits) or not set(fits) <= set(FITS) or replay and resume:
        raise ValueError("Use positive jobs, distinct registered fits and resume only during evaluation")
    with ProcessPoolExecutor(jobs) as pool:
        for i in fits:
            dst = trial(i)
            if replay or resume and dst.exists():
                recorded = read(i)
                if not replay:
                    print("Validated warm-up", i, flush=True)
                    continue
            elif dst.exists():
                raise FileExistsError(f"Use --resume or --replay to keep {dst}")
            print("Measuring warm-up", i, flush=True)
            data = {**metadata(i), **_measure(pool, i)}
            check(data, metadata(i))
            if replay:
                for k, a in recorded.items():
                    np.testing.assert_array_equal(data[k], a, err_msg=f"Warm-up {i} {k}")
            else:
                archive.output(dst, **data)
                read(i)
            print("Replayed" if replay else "Recorded", "warm-up", i, flush=True)


def validate():
    files = {trial(i) for i in FITS}
    if set(TRIALS.rglob("*.npz")) != files:
        raise ValueError("Missing or unexpected warm-up trial files")
    for i in FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def _descriptive(a, b):
    change = statistics.effect(a, b)
    del change["p"]
    return change


def contrasts(values, *, primary=False):
    """Take both sides of the rehearsal interaction inside each fit."""
    differences = {f"{a}-{b}": _descriptive(values[a], values[b]) for a, b in (*PRIMARY, *SECONDARY)}
    frozen, rehearsed = (np.asarray(differences[f"{a}-{b}"]["blocks"]) for a, b in PRIMARY)
    differences["interaction"] = _descriptive(rehearsed, frozen)
    if primary:
        tests = {f"{a}-{b}": statistics.effect(values[a], values[b]) for a, b in PRIMARY}
        return statistics.family(tests), {k: v for k, v in differences.items() if k not in tests}
    return differences


def _reader(case, stage):
    return "physics" if stage == "physics" else f"{case}-{stage}"


def prediction(values):
    """Weight individual steps equally and preserve the three history ages."""

    def describe(scores):
        return {
            **dict(zip(retention.PRED_FIELDS, scores.mean(0).tolist(), strict=True)),
            "motion_blocks": scores[:, 0].tolist(),
            "feedback_blocks": scores[:, 3].tolist(),
        }

    by_age = values.mean(2)
    all_steps = np.average(by_age, axis=1, weights=AGES)
    return {
        **describe(all_steps),
        "ages": {
            name: describe(scores) for name, scores in zip(("1", "2-8", "9-48"), by_age.swapaxes(0, 1), strict=True)
        },
    }


def interventions(belief, forecast, trace):
    """Pool action gaps for ordering, keeping paired fit scores separately."""

    def pooled(a):
        return a.reshape(-1, *a.shape[2:])

    tests = {}
    for j, delay in enumerate(archive.DELAYS):
        b, f = belief[:, :, j], forecast[:, :, j]
        tests[str(delay)] = {}
        for horizon in HORIZONS:
            actual = trace[:, :, j, ..., : horizon // 40].mean(-1)
            row = effects.metrics(pooled(b), pooled(f), pooled(actual))
            # The anchor's self-assessment belongs only to the anchor. Only
            # retain metrics computed from each reader's own forecast gaps.
            report = {k: row[k] for k in ("ordering", "alternatives", "choice", "mae", "without", "ties")}
            per_fit = [effects.metrics(*args) for args in zip(b, f, actual, strict=True)]
            report["weighted_by_fit"] = [m["ordering"]["weighted"] for m in per_fit]
            report["gain_by_fit"] = [m["choice"]["gain"] for m in per_fit]
            tests[str(delay)][str(horizon)] = report
    return tests


def call_controls(rows, online):
    records = {}
    for k in CALLS:
        x = rows[k]
        records[k] = {
            "mean": float(x[..., 0].mean()),
            "ordinary": statistics.counts(x, 0),
            "delayed_failures": statistics.counts(x, 1),
            "blocks": statistics.endpoint(x).tolist(),
        }
    once, state, private = (records[k]["blocks"] for k in CALLS)
    return {
        **records,
        "memory": _descriptive(state, once),
        "extra": _descriptive(private, once),
        "revision": _descriptive(private, state),
        "information": _descriptive(online["blocks"], private),
    }


def summarize(data):
    """All arrays here begin with the independent training fit."""
    study = {"fits": list(FITS), "starts": [starts(i) for i in FITS]}
    differences = {}
    for stage in STAGES[1:]:
        rows = {k: data[stage][:, j] for j, k in enumerate(CASES)}
        records = {k: statistics.summary(x) for k, x in rows.items()}
        main = {k: r["blocks"] for k, r in records.items()}
        extra = {k: x[:, statistics.EXTRA, ..., 0].mean((1, 2, 3)) for k, x in rows.items()}
        if stage == "online":
            study["records"] = records
            study["tests"], study["secondary"] = contrasts(main, primary=True)
        else:
            for record in records.values():
                record["calls"] = 1.0  # drive.group uses a fixed single call every 80 ms.
            study[stage] = records
            differences[stage] = contrasts(main)
        differences[stage + "_transfer"] = contrasts(extra)
    study["differences"] = differences
    study["calls"] = {
        k: call_controls({method: data[method][:, j] for method in CALLS}, study["records"][k])
        for j, k in enumerate(CASES)
    }
    study["prediction"] = {_reader(*reader): prediction(data["motion"][:, j]) for j, reader in enumerate(READERS)}
    study["forecast_changes"] = {
        stage: {
            field: contrasts({k: study["prediction"][_reader(k, stage)][field + "_blocks"] for k in CASES})
            for field in ("motion", "feedback")
        }
        for stage in STAGES[1:]
    }
    study["interventions"] = {
        _reader(*reader): interventions(data["belief"], data["forecast"][:, j], data["trace"])
        for j, reader in enumerate(READERS)
    }
    return study


def summary():
    rows = [read(i) for i in FITS]
    return summarize({k: np.stack([r[k] for r in rows]) for k in shapes()})


def results(study):
    from .tables import bodies, by_fit, estimate, failures, number, performance, table

    labels = warmup.LABELS
    names = {f"{a}-{b}": f"{labels[a]} − {labels[b]}" for a, b in (*PRIMARY, *SECONDARY)}
    names["interaction"] = "Interaction"
    readers = {
        _reader(k, s): "Physics" if s == "physics" else f"{labels[k]} · {s}"
        for s in STAGES
        for k, stage in READERS
        if stage == s
    }
    tests = study["tests"]
    online = {**tests, **study["secondary"]}
    diff = study["differences"]
    passed = sum(v["passed"] for v in tests.values())
    text = [
        "# Does a motor warm-up improve later control?",
        "[Training schedules](warmup-design.md) · [Measurement protocol](warm-measurements.md) · [Second simulator](warm-transfer.md)",
        (
            f"**{passed} of 2 comparisons met the criteria for higher final reward.** "
            "Each test pairs twelve fits on seven bodies, eight starts and both motor delays. "
            "Only these two comparisons enter the Holm correction. All other differences are descriptive."
        ),
        table(
            "Online comparison|Reward change [95% interval]|Improved fits|One-sided p|Holm p|Met criteria",
            (
                (
                    names[k],
                    estimate(r, 5),
                    f"{r['positive']}/12",
                    number(r["p"], 6),
                    number(r["adjusted"], 6),
                    "yes" if r["passed"] else "no",
                )
                for k, r in tests.items()
            ),
        ),
        "## When did the difference appear?",
        (
            "Warm and Goals issue commands every 80 ms. Online also receives a fresh packet halfway through "
            "each interval. The last column covers four additional bodies in the same simulator. "
            "Interaction is the second primary difference minus the first, paired within each fit."
        ),
        table(
            "Comparison|Warm [95% interval]|Goals [95% interval]|Online [95% interval]|Online transfer [95% interval]",
            (
                (
                    name,
                    *(
                        estimate(v[k])
                        for v in (
                            diff["warm"],
                            diff["goals"],
                            online,
                            diff["online_transfer"],
                        )
                    ),
                )
                for k, name in names.items()
            ),
        ),
        "## Reward and failures",
        (
            "Each failure column gives the number of events without delay and with 40 ms delay. "
            "A single visit can contain multiple failures."
        ),
    ]
    for k, title in (("warm", "Warm"), ("goals", "Goals"), ("records", "Online")):
        rows = study[k]
        text.extend(
            [
                "### " + title,
                performance(rows, CASES, name=labels.get),
                failures(rows, CASES, name=labels.get),
            ]
        )
    text.extend(
        [
            "### Final reward by body and fit",
            bodies(study["records"], CASES, name=labels.get),
            by_fit(study, CASES, name=labels.get),
            "## What does the second call contribute?",
            (
                "State carries a private update forward while holding the current command. Private also allows "
                "a command revision. Fresh adds the halfway reading and changes feedback timing. All four schedules "
                "use the same final weights on the seven primary bodies."
            ),
            table(
                "Policy|Once|State − Once [95% interval]|Private − Once [95% interval]|Private − State [95% interval]|Fresh − Private [95% interval]",
                (
                    (
                        labels[k],
                        number(v["once"]["mean"]),
                        *(estimate(v[x]) for x in ("memory", "extra", "revision", "information")),
                    )
                    for k in CASES
                    for v in [study["calls"][k]]
                ),
            ),
            "## Forecasts on unfamiliar cables",
            (
                "Each entry is a mean absolute error. Both forecasts cover the next 80 ms. "
                "The three age columns separate the first observation from later observations on the same histories. "
                "All steps receive equal weight in the overall mean. The Online forecast was trained at 40 ms."
            ),
        ]
    )
    baseline = study["prediction"]["physics"]
    text.append(
        f"Predicting no movement gives {number(baseline['stationary'], 6)} error. "
        f"Repeating the previous displacement gives {number(baseline['velocity'], 6)}. "
        f"Repeating feedback gives {number(baseline['previous'], 6)}."
    )
    text.append(
        table(
            "Reader|Movement|1|2–8|9–48|Feedback|1|2–8|9–48",
            (
                (
                    name,
                    *(number(x[field], 6) for field in ("motion", "miss") for x in (r, *r["ages"].values())),
                )
                for key, name in readers.items()
                for r in [study["prediction"][key]]
            ),
        )
    )
    text.extend(
        [
            (
                "The following paired changes use the same two training comparisons as the final control tests. "
                "Here negative means a smaller error. The intervals are descriptive. At Warm, the motor-only "
                "update must leave the Physics forecasts unchanged on forced histories."
            ),
            table(
                "Comparison|Error|Warm [95% interval]|Goals [95% interval]|Online [95% interval]",
                (
                    (
                        names[k],
                        field.capitalize(),
                        *(estimate(study["forecast_changes"][s][field][k], 6) for s in STAGES[1:]),
                    )
                    for k in tests
                    for field in ("motion", "feedback")
                ),
            ),
            "## Can each reader rank the same actions?",
            (
                "The final Sequential controller supplied every history and every continuation. "
                "Order gives pair accuracy weighted by the physical reward gap. The Alternatives column excludes the sent command. "
                "Forecast gain compares the realized reward of the reader’s highest forecast with the sent command. "
                "The best realized gain uses hindsight across the same seven commands. No alternative controlled a live visit."
            ),
            (
                "The 40 ms outcome with 40 ms delay is fixed before a new command arrives, so ordering is undefined. "
                "The 160 ms outcome includes subsequent reactions. Earlier readers also face a different input clock. "
                "These measurements alone cannot show whether forecasts guide the learned motor output."
            ),
        ]
    )
    for delay, horizon in ((0, 40), (0, 160), (40, 160)):
        scores = {k: v[str(delay)][str(horizon)] for k, v in study["interventions"].items()}
        choice = scores["physics"]["choice"]
        text.extend(
            [
                f"### {horizon} ms outcome with {delay} ms delay",
                f"Mean sent reward was {number(choice['sent'], 6)}. The best realized gain was {number(choice['possible'], 6)}.",
                table(
                    "Reader|Order|Alternatives|Forecast gain|Best minus forecast",
                    (
                        (
                            name,
                            number(r["ordering"]["weighted"]),
                            number(r["alternatives"]["weighted"]),
                            number(r["choice"]["gain"], 6),
                            number(r["choice"]["missed"], 6),
                        )
                        for k, name in readers.items()
                        for r in [scores[k]]
                    ),
                ),
            ]
        )
    return "\n\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or args.resume and args.replay:
        parser.error("Use positive jobs, distinct fits and resume only during evaluation")
    evaluate(args.fits, args.jobs, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
