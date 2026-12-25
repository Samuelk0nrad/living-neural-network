"""Paired evaluation of proposed and issued commands. The fitted block is the sampling unit."""

from functools import lru_cache

import numpy as np

from .. import control_results, latency_results, transfer_check, transfer_results
from ..adaptation import results
from . import (
    budget,
    cable,
    fit,
    followup,
    headroom,
    paired,
    selection,
    spec,
    timing,
    visits,
)

LABELS = {
    "baseline": "Rank",
    "direct-select": "Direct",
    "refine-slope": "Refinement",
    "hybrid-utility": "Hybrid",
    "uniform": "Uniform draws",
    "corners": "Full strength",
    "solo": "Direct alone",
    "direct-static": "Direct without history",
    "hybrid-static": "Hybrid without history",
    "prior": "Prior",
    "noisy": "Noisy Rank",
    "hybrid-noisy": "Hybrid with Noisy Rank",
    "wide40": "Rank · 40",
    "wide128": "Rank · 128",
    "split": "Rank in two batches",
}
LABELS.update({k: LABELS[k.removeprefix("eleven-")] + " · 11" for k in budget.SMALL})
LABELS.update({k: LABELS[k.removeprefix("rescore-")] + " + residual" for k in followup.RESCORED})
LABELS.update({k: LABELS[k.partition("-")[2]] + " + " + k.partition("-")[0] for k in followup.horizon.CASES})
BODIES = dict(
    zip(
        spec.BODIES,
        (
            "Telescoping arm",
            "Reaching arm",
            "Drone",
            "Cart and pole",
            "Tracker",
            "Quadcopter",
            "Rover",
            "Tilting tray",
            "Overhead crane",
            "Connected tanks",
            "Wheel",
        ),
        strict=True,
    )
)
GROUPS = {"main": slice(0, len(spec.MAIN)), "transfer": slice(len(spec.MAIN), None)}
DRAWS = results.resample(spec.FITS, visits.P.allocation[2])
COUNTED = tuple(transfer_check.FAILURES)


def blocks(x):
    a = np.asarray(x, dtype=float)
    if a.shape[0] != len(spec.FITS) or not np.isfinite(a).all():
        raise ValueError("Expected finite scores in twelve independent blocks")
    return a.reshape(len(spec.FITS), -1)


def paired_score(x, y):
    summary = transfer_results.paired(blocks(x), blocks(y), DRAWS, inits=spec.FITS)
    return {k: summary[k] for k in ("gain", "low", "high", "positive", "negative")}


def gate(tests):
    raw = {k: results.sign_test(tests[k]["positive"], tests[k]["negative"]) for k in fit.PRIMARY}
    adjusted = results.holm(raw)
    return {
        k: {
            "p": raw[k],
            "adjusted": adjusted[k],
            "passed": bool(
                tests[k]["gain"] > 0 and tests[k]["low"] > 0 and tests[k]["positive"] >= 10 and adjusted[k] < 0.05
            ),
        }
        for k in fit.PRIMARY
    }


def drives(raw, cases=fit.CASES):
    values, failures = {}, {}
    for k in cases:
        v, failures[k] = latency_results.measurements(raw, k, protocol=visits.P)
        v.update(control_results.after_swap([raw[k, i] for i in spec.FITS]))
        for body in spec.BODIES:
            v["both_" + body] = (v[body] + v["delayed_" + body]) / 2
        for g, names in (("transfer", spec.EXTRA), ("main", spec.MAIN)):
            both = np.concatenate([v["both_" + b] for b in names], axis=1)
            if g == "main" and not np.array_equal(both, v["both"]):
                raise ValueError("Main body or timing order differs from the original protocol")
            v[g + "_both"] = both
        values[k] = v
    return values, failures


def summarize_drives(values, failures):
    records = {}
    ref = values["baseline"]
    for k, v in values.items():
        changes = {name: paired_score(a, ref[name]) for name, a in v.items()}
        old = latency_results.adoption(
            {"original": changes}, {"original": failures["baseline"], k: failures[k]}, k, results.PROTECTED
        )
        records[k] = {
            "label": LABELS[k],
            "means": {name: float(a.mean()) for name, a in v.items()},
            "difference": changes,
            "failures": failures[k],
            "guards": old,
            "by_fit": blocks(v["both"]).mean(1).tolist(),
        }
    tests = gate({k: records[k]["difference"]["both"] for k in fit.PRIMARY})
    for k, row in records.items():
        row["test"] = tests.get(k)
        row["eligible"] = bool(tests.get(k, {}).get("passed") and row["guards"]["promote"])
    return records


def alternatives(values):
    comparisons = [(k, c) for k in fit.PRIMARY for c in ("uniform", "corners")]
    comparisons.extend(
        [
            ("direct-select", "direct-static"),
            ("hybrid-utility", "hybrid-static"),
            ("direct-select", "solo"),
            ("hybrid-utility", "direct-select"),
        ]
    )
    return [
        {
            "case": k,
            "reference": c,
            **{
                v: paired_score(values[k][v], values[c][v])
                for v in ("both", "transfer_both", "main", "delayed", "long", "change")
            },
        }
        for k, c in comparisons
    ]


def omitted(values, k, reference="baseline"):
    out = {}
    for b in spec.MAIN:
        idx = [v for v in spec.MAIN if v != b]

        def x(key, idx=idx):
            return np.concatenate([values[key]["both_" + v] for v in idx], axis=1)

        out[b] = paired_score(x(k), x(reference))
    return out


def fixed(data):
    groups = {**GROUPS, **{key: slice(j, j + 1) for j, key in enumerate(spec.BODIES)}}
    out = {}
    for group, idx in groups.items():
        out[group] = {}
        for j, key in enumerate(fit.CASES):
            v = {name: a[:, idx, ..., j] for name, a in data.items()}
            out[group][key] = {
                "means": {f: float(a.mean()) for f, a in v.items()},
                "selected": paired_score(v["selected"], data["selected"][:, idx, ..., 0]),
                "best": paired_score(v["best"], data["best"][:, idx, ..., 0]),
                "gain_when_added": float(np.mean(v["gain"][v["additional"] > 0])) if np.any(v["additional"]) else None,
            }
    return out


def verify_training():
    for init in spec.FITS:
        inputs = set()
        streams = set()
        for case in fit.LEARNED:
            fit.load(init, case)
            meta = fit.metadata(init, case)
            inputs.add(meta["inputs"])
            streams.add(meta["schedule"])
        if len(inputs) != 1 or len(inputs.pop()) != 64 or streams != {fit.schedule(init)}:
            raise ValueError("Proposal models have different training sets or optimizer schedules")


@lru_cache(maxsize=1)
def study():
    verify_training()
    raw = visits.read()
    values, failures = drives(raw)
    records = summarize_drives(values, failures)
    with np.load(headroom.OUTPUT, allow_pickle=False) as data:
        wider = headroom.summary(dict(data))
    return {
        "records": records,
        "contrasts": alternatives(values),
        "omit": {k: omitted(values, k) for k in fit.PRIMARY},
        "headroom": wider,
        "fixed": fixed(paired.read(raw)),
    }


def native_metrics(x):
    """Shape is fit, start, body, delay, field. All four averages use the identical blocks."""
    # The full visits are body-major, with timing averaged within paired starts.
    by_body = x[..., 0].swapaxes(1, 2)
    main = by_body[:, GROUPS["main"]]
    return {
        "both": main.mean(-1),
        "main": main[..., 0],
        "delayed": main[..., 1],
        "transfer_both": by_body[:, GROUPS["transfer"]].mean(-1),
        **{"both_" + b: by_body[:, j].mean(-1) for j, b in enumerate(spec.BODIES)},
    }


def native_failures(x):
    return {k: int(x[:, :, spec.BODIES.index(k), 0, 3].sum()) for k in COUNTED}


def estimates(x, ref):
    return {name: dict(mean=float(a.mean()), **paired_score(a, ref[name])) for name, a in x.items()}


def cheaper():
    main, _ = drives(visits.read())
    raw = dict(zip(budget.CASES, budget.read(), strict=True))
    values = {k: native_metrics(x) for k, x in raw.items()}
    return {
        k: {
            "rank": estimates(x, main["baseline"]),
            "matched": estimates(x, values["eleven-baseline"]),
            "full": estimates(x, main[k.removeprefix("eleven-") if k in budget.SMALL else "baseline"]),
            "failures": native_failures(raw[k]),
            "omit": omitted({"baseline": main["baseline"], k: x}, k),
        }
        for k, x in values.items()
    }


def extended():
    x = followup.read()
    raw = dict(zip(followup.CASES, x, strict=True))
    values = {k: native_metrics(v) for k, v in raw.items()}
    out = {}
    for k, v in raw.items():
        base = k if k in followup.PRIMARY else k.partition("-")[2]
        out[k] = {
            "rank": estimates(values[k], values["baseline"]),
            "matched": estimates(values[k], values[base]),
            "omit": omitted(values, k, base),
            "failures": native_failures(v),
            "base": base,
            "motor": {
                name: float(v[:, :, GROUPS["main"], :, j].mean()) for j, name in enumerate(followup.FIELDS[5:], 5)
            },
        }
    return out


def switching():
    x = cable.read()
    return dict(zip(cable.CASES, np.moveaxis(x, 2, 0), strict=True))


def latency():
    return {
        name: {k: timing.summary(x) for k, x in zip(timing.CASES, trial, strict=True)}
        for name, trial in zip(timing.LABELS, timing.read(), strict=True)
    }


def selectors():
    x = selection.read()
    return {g: np.moveaxis(x[:, idx], (-3, -2, -1), (0, 1, 2)) for g, idx in GROUPS.items()}
