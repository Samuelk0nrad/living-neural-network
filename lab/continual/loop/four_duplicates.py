"""Nominal four-device controls and exact comparisons of available public results."""

import json
import math
import re
from collections.abc import Mapping
from numbers import Real

import numpy as np

from lab.continual.loop import cold_scan

PARAMETERS = ("mix.weight", "mix.bias", "read.weight", "read.bias")


def _signature(job, lesson):
    study = job["study"].copy()
    del study["lessons"]
    row = lesson.copy()
    del row["name"]
    # In the release, teacher search uses the existing tape and its loss is
    # multiplied by this row's teacher weight. It consumes no random draws.
    if not row.get("teacher"):
        study.pop("teacher_iterations", None)
    if study["pre"] and row.get("scale") == 0:
        # Zero physics gradient, zero decay. Control resets AdamW and reseeds
        # after graph capture. The saved history and step count can still differ.
        study["pre"] = 0
        study.pop("pre_rate", None)
        del row["scale"]
    # Keep seed, ordered shapes, windows, coaching and tape settings, even
    # for controls. A different draw schedule can change the entire trajectory.
    return json.dumps([job["parent_sha256"], study, row], sort_keys=True, allow_nan=False)


def groups(jobs):
    """Map every (key, lesson) to the first nominal match in input order.

    Pass ordered (key, job) pairs, an ordered key -> job mapping or plan job
    dictionaries augmented with key. The released job values alone lack IDs.
    Use queue order for the full plan. This function never inspects results.
    """
    first, canonical, seen = {}, {}, set()
    if isinstance(jobs, Mapping):
        jobs = jobs.items()
    for entry in jobs:
        if isinstance(entry, Mapping):
            if "key" not in entry:
                raise ValueError("Supply the plan key with each job")
            key, job = entry["key"], entry
        else:
            key, job = entry
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Expected distinct job keys")
        seen.add(key)
        parent = job["parent_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", parent) or job["parent"] != parent + ".npz":
            raise ValueError(f"Unexpected released parent path for {key}")
        study = job["study"]
        if type(study.get("seed")) is not int or study["seed"] < 0 or not study["lessons"]:
            raise ValueError(f"Expected a training seed and lessons for {key}")
        for lesson in study["lessons"]:
            name = lesson["name"]
            slot = key, name
            if not isinstance(name, str) or not name or slot in canonical:
                raise ValueError(f"Expected distinct lesson names for {key}")
            canonical[slot] = first.setdefault(_signature(job, lesson), slot)
    return canonical


def _weights(left, right):
    if any(not set(PARAMETERS).issubset(data) for data in (left, right)):
        raise ValueError("Supply all four control arrays for each comparison")
    changed = {}
    for name in PARAMETERS:
        a, b = np.asarray(left[name]), np.asarray(right[name])
        if not a.size or a.shape != b.shape or any(x.dtype != np.float32 or not np.isfinite(x).all() for x in (a, b)):
            raise ValueError(f"Expected matching finite float32 parameters for {name}")
        if not np.array_equal(a, b):
            changed[name] = float(np.abs(b.astype(float) - a).max())
    return changed


def _means(act):
    rows = {}
    protocol = None
    for key, result in act.items():
        if protocol is None:
            protocol = result["protocol"]
        if not protocol or result["protocol"] != protocol:
            raise ValueError("Different act protocols")
        families = result["by_family"]
        if not families or not all(families.values()):
            raise ValueError("Missing act family results")
        if "shapes" in protocol and families.keys() != {s["family"] for s in protocol["shapes"]}:
            raise ValueError("Act families differ from the evaluation protocol")
        names = next(iter(families.values())).keys()
        for family, lessons in families.items():
            if lessons.keys() != names:
                raise ValueError("Missing lesson in act family results")
            for name, scores in lessons.items():
                value = scores["mean"]
                if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                    raise ValueError("Expected finite act means")
                rows.setdefault((key, name), {})[family] = float(value)
    return rows


def _act(left, right):
    if left.keys() != right.keys():
        raise ValueError("Different act families for repeated controls")
    return {f: right[f] - left[f] for f in sorted(left) if left[f] != right[f]}


def _flights(launches):
    rows = {}
    protocol = wiring = None
    for key, data in launches.items():
        panel = dict(data)
        meta = cold_scan.validate(panel)
        settings = {k: v for k, v in meta.items() if k not in ("models", "weights")}
        if protocol is None:
            protocol, wiring = settings, panel["wiring"]
        if protocol != settings or not np.array_equal(wiring, panel["wiring"]):
            raise ValueError("Unpaired launch protocols or wiring")
        for name, values in zip(meta["models"], panel["values"], strict=True):
            rows[key, name] = {
                f"{width}/{mode}": values[j, k]
                for j, width in enumerate(meta["channels"])
                for k, mode in enumerate(meta["modes"])
            }
    return rows


def _launches(left, right):
    changed = {}
    for view, a in left.items():
        b = right[view]
        different = np.any(a != b, axis=1)
        if different.any():
            peak = np.abs(b.astype(float) - a).max(axis=0)
            changed[view] = {
                "indices": np.flatnonzero(different).tolist(),
                "max_abs": {k: float(v) for k, v in zip(cold_scan.METRICS, peak, strict=True) if v},
            }
    return changed


def _checks(canonical, rows, compare):
    if rows.keys() - canonical.keys():
        raise ValueError("Unexpected job or lesson in results")
    first, checks = {}, []
    for slot, group in canonical.items():
        if slot not in rows:
            continue
        ref = first.setdefault(group, slot)
        if ref != slot:
            checks.append(
                {
                    "canonical": list(group),
                    "reference": list(ref),
                    "repeat": list(slot),
                    "differences": compare(rows[ref], rows[slot]),
                }
            )
    return {
        "available": len(rows),
        "nominal": len(first),
        "compared": len(checks),
        "different": sum(bool(c["differences"]) for c in checks),
        "checks": checks,
    }


def report(jobs, *, weights=None, act=None, launches=None):
    """Check independent subsets against their first available group members.

    Supply verified control parameter mappings by (key, lesson), control.act
    dictionaries by key, and flight panels by key. Missing rows stay untested.
    Weight differences are maximum absolute parameter changes by array. Act
    differences are repeat minus reference by family. Launch indices are
    zero-based within each channel/mode. Empty differences mean exact numeric
    agreement for that check. No archive metadata enters parameter equality.
    """
    canonical = groups(jobs)
    repeats = [{"canonical": list(group), "repeat": list(slot)} for slot, group in canonical.items() if slot != group]
    return {
        "slots": len(canonical),
        "nominal": len(set(canonical.values())),
        "repeated_groups": len({group for slot, group in canonical.items() if group != slot}),
        "repeated_controls": len(repeats),
        "repeats": repeats,
        "weights": _checks(canonical, weights or {}, _weights),
        "act": _checks(canonical, _means(act or {}), _act),
        "launches": _checks(canonical, _flights(launches or {}), _launches),
    }
