"""Publish checked, portable Round 10 inputs for NumPy-only reanalysis."""

import argparse
import gzip
import hashlib
import io
import json
from itertools import product

import numpy as np

from .. import latency_results
from ..adaptation import study
from ..decisions import audit
from . import (
    choices,
    distribution,
    diversity,
    fit,
    generate,
    replication,
    scenes,
    scoring,
    spec,
    stress,
    visits,
)

DATA = choices.DATA
PRIMARY = visits.protocol(choices.ALL)
NORMALIZATION = {"mean", "scale", "unit", "row_scale", "spread_scale"}


def encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":"), ensure_ascii=False).encode()


def save_json(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(encode(obj), compresslevel=6, mtime=0))
    tmp.replace(path)


def read_json(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(w):
    # Recover the uncompressed, numeric checkpoint used by the live controller.
    stream = io.BytesIO()
    np.savez(stream, **w)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def paths(tag=""):
    return {
        k: DATA / f"{tag}{k}.{suffix}"
        for k, suffix in (
            ("decisions", "npz"),
            ("weights", "npz"),
            ("training", "json.gz"),
            ("visits", "json.gz"),
        )
    }


def validate_tapes(tapes, *, cross):
    base = (len(spec.FITS), int(np.prod(choices.SHAPE)))
    shapes = {
        "history": (*base, spec.PAST, len(spec.FIELDS)),
        "menu": (*base, spec.WIDTH, len(spec.COLUMNS)),
        "rewards": (*base, spec.WIDTH),
        "failures": (*base, spec.WIDTH),
        "live": base,
    }
    if cross:
        shapes["cross"] = base
    if set(tapes) != shapes.keys() or any(
        tapes[k].shape != shape or not np.isfinite(tapes[k]).all() for k, shape in shapes.items()
    ):
        raise ValueError("Missing or non-finite decision inputs")
    t = np.tile(audit.CHECKS, base[1] // len(audit.CHECKS))
    valid = np.arange(spec.PAST)[None, :] >= (spec.PAST - t)[:, None]
    h = tapes["history"]
    if not np.all(h[..., 0] == valid) or np.any(h[:, ~valid]) or (h[..., -2:] < 0).any():
        raise ValueError("Incorrect causal history or padding")
    offered = np.arange(spec.WIDTH)[None, :] < (19 + 2 * (t % 2))[:, None]
    m = tapes["menu"]
    if not np.all(m[..., 0] == offered) or np.any(m[:, ~offered]):
        raise ValueError("Incorrect command padding")
    for field in ("live", "cross") if cross else ("live",):
        x = tapes[field]
        if x.dtype.kind not in "iu" or np.any((x < 0) | (x >= offered.sum(1))):
            raise ValueError("Invalid recorded command")
    if (tapes["failures"] < 0).any() or np.any(tapes["rewards"][:, ~offered]) or np.any(tapes["failures"][:, ~offered]):
        raise ValueError("Invalid branch results")


def keyed(records, keys, expected):
    by_key = {tuple(r[k] for k in keys): r for r in records}
    if set(by_key) != set(expected) or len(by_key) != len(records):
        raise ValueError("Unexpected, missing or duplicate fits")
    return by_key


def check_training(doc, weights, p):
    first = p == PRIMARY
    sources = spec.SOURCES if first else ("original",)
    methods = (*scoring.CONSTANTS, *scoring.LEARNED, *scoring.PLANS) if first else replication.CASES[1:]
    bases = keyed(doc["base"], ("init", "role"), product(p.INITS, sources))
    fitted = keyed(doc["post"], ("init", "case"), product(p.INITS, methods))
    if {key for key, w in weights.items() if w} != set(fitted):
        raise ValueError("Inconsistent numeric weights")
    for (i, case), row in bases.items():
        study.check_fit(row, i, case)
        control = bases[i, "original"]
        if any(row[k] != control[k] for k in ("short_data", "long_data", "schedule")):
            raise ValueError("Different pretraining draws or minibatches")
        if row["sha256"] != row["time"]["sha256"]:
            raise ValueError("Timing record from another base")
    if first:
        streams = keyed(
            [dict(r, **r["settings"]) for r in doc["streams"]], ("init", "split"), product(p.INITS, ("post", "tune"))
        )
        tails = keyed(doc["replanned"], ("init",), product(p.INITS))
        for (i, split), row in streams.items():
            n, seed = generate.SPLITS[split]
            if (row["model"], row["count"], row["stream"], row["rows"], row["cuts"]) != (
                bases[i, "original"]["sha256"],
                n,
                seed,
                n * 128,
                list(scenes.CUTS),
            ) or row["total"]["n"] != n * 128:
                raise ValueError("Changed rollout schedule")
            if split == "post" and (tails[i,]["source"] != row["sha256"] or tails[i,]["rows"] != n * 128):
                raise ValueError("Wrong replanning source")
    keys = {}
    schedules = {i: fit.schedule(i, 65536) for i in p.INITS}
    for i, case in product(p.INITS, p.PRIMARY):
        sha = bases[i, "fit-cross" if case == "fit-cross" else "original"]["sha256"]
        if case in methods:
            row = fitted[i, case]
            params = weights[i, case]
            if sha != row["base"] or identity(params) != row["sha256"]:
                raise ValueError("Incorrect scorer or source network")
            if case in scoring.CONSTANTS:
                lo, size = (0, 101) if case == "fixed" else (-100, 301)
                grid = row["costs"]
                if len(grid) != size or row["updates"] or float(params["weight"]) != (lo + np.argmin(grid)) / 100:
                    raise ValueError("Wrong fixed blend")
            elif row["updates"] != 2048 or row["schedule"] != schedules[i]:
                raise ValueError("Different post-training order or budget")
            if first:
                source = streams[i, "tune" if case in scoring.CONSTANTS else "post"]
                if (row["data"], row["rows"]) != (source["sha256"], source["rows"]):
                    raise ValueError("Wrong post-training split")
                if row["stored"] != sum(v.size for v in params.values()):
                    raise ValueError("Wrong stored parameter count")
                if case in scoring.PLANS and row["target_sha256"] != tails[i,]["labels"][case]:
                    raise ValueError("Replanning labels changed")
            else:
                mode = row["mode"]
                if (
                    case not in replication.ORDERS[mode]
                    or row["impact"]["n"] != 65536
                    or row["data"] != fitted[i, replication.ORDERS[mode][0]]["data"]
                ):
                    raise ValueError("Wrong replication data")
            sha = scoring.key(sha, case, row["sha256"])
        keys[case, i] = sha
    return keys


def check_visits(raw, p, keys):
    if any(raw[k] != v for k, v in json.loads(encode(p.settings())).items()):
        raise ValueError("Wrong driving protocol")
    rows = latency_results.indexed(raw, protocol=p)
    for (case, i), row in rows.items():
        if row["sha256"] != keys[case, i] or tuple(row["recipe"]) != p.CASES[case]:
            raise ValueError("Wrong controller in driving archive")
    return rows


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def inputs(tag=""):
    files = paths(tag)
    p = replication.P if tag else PRIMARY
    tapes = arrays(files["decisions"])
    raw = arrays(files["weights"])
    doc = read_json(files["training"])
    if (generate.digest(tapes), generate.digest(raw)) != (doc["decisions"], doc["weights"]):
        raise ValueError("Changed decision inputs or parameters")
    validate_tapes(tapes, cross=not tag)
    if tag:
        weights = {(i, c): {} for i, c in product(p.INITS, p.PRIMARY[1:])}
        for key, value in raw.items():
            i, case, field = key.split("/")
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite parameters")
            weights[int(i), case][field] = value
    else:
        weights = choices.load_weights(raw, choices.ALL)
    keys = check_training(doc, weights, p)
    return tapes, weights, doc, keys


def publish_training(tag=""):
    files = paths(tag)
    if tag:
        tapes, weights, post = replication.read_cache()
        source = study.records(replication.CACHE / "base", ("original",), replication.P.INITS)
        more = {}
    else:
        tapes, weights, post = choices.read_cache(choices.ALL)
        source = study.records(spec.CACHE / "base", spec.SOURCES, spec.FITS)
        streams = distribution.collect()
        tails = []
        for i in spec.FITS:
            meta = json.loads((generate.folder(i) / "tails.json").read_text())
            x, info = fit.load_data(i, "post", spec.base(i)[1])
            meta["labels"] = {k: fit.targets(i, k, x, info["sha256"])[1] for k in scoring.PLANS}
            tails.append(meta)
        pilots = [json.loads((spec.CACHE / f"diversity-{i}.json").read_text()) for i in diversity.PILOTS]
        more = {"streams": streams, "replanned": tails, "pilots": pilots}
    packed = choices.serialize(weights)
    doc = dict(base=source, post=post, decisions=generate.digest(tapes), weights=generate.digest(packed), **more)
    for key, obj in (("decisions", tapes), ("weights", packed)):
        tmp = files[key].with_suffix(".part")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **obj)
        tmp.replace(files[key])
    save_json(files["training"], doc)
    inputs(tag)


def publish_visits(tag=""):
    keys = inputs(tag)[-1]
    p = replication.P if tag else PRIMARY
    options = {"p": p, "folder": replication.VISITS, "loader": replication.controller} if tag else {}
    records = visits.archive(p.PRIMARY, **options)
    check_visits(json.loads(encode(records)), p, keys)
    save_json(paths(tag)["visits"], records)


def check_stress(records, keys, p=PRIMARY):
    runs = keyed([dict(r, **r["settings"]) for r in records], ("case", "init"), product(p.PRIMARY, p.INITS))
    for (case, i), row in runs.items():
        base = keys["fit-cross" if case == "fit-cross" else "original", i]
        if row["settings"] != stress._settings(i, case, False, "cuda", base, keys[case, i]):
            raise ValueError("Unexpected stress controller")
        for layout in range(len(scenes.STRESS)):
            if row["draws"][layout] != stress._schedule(i, layout, False)[0]:
                raise ValueError("Mismatched cable simulation draws")
        n = len(scenes.STRESS) * stress.COUNT
        cov, s = row["coverage"], row["summary"]
        if (cov["visits"], cov["controls"], cov["decisions"], s["all"]["n"]) != (n, n, n * stress.STEPS, n):
            raise ValueError("Incomplete cable visits")
        if set(s["by_kind"]) != set(stress.NAMES) or cov["by_kind"] != {k: v["n"] for k, v in s["by_kind"].items()}:
            raise ValueError("Missing cable conditions")
        for key in ("by_kind", "by_delay", "by_layout"):
            parts = s[key].values()
            if sum(v["n"] for v in parts) != n:
                raise ValueError("Incomplete cable group")
            for field in ("post", "post_clean", "late", "true", "clean", "cost8"):
                if not np.isclose(sum(v[field] * v["n"] for v in parts) / n, s["all"][field], rtol=0, atol=1e-12):
                    raise ValueError("Cable subgroup scores disagree")
    return runs


def publish_stress(tag=""):
    p = replication.P if tag else PRIMARY
    records = [stress.load(i, case)[1] for i, case in product(p.INITS, p.PRIMARY)]
    check_stress(records, inputs(tag)[-1], p)
    save_json(DATA / f"{tag}stress.json.gz", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phases",
        nargs="+",
        choices=("training", "visits", "stress", "repeat-training", "repeat-visits", "repeat-stress"),
    )
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    for phase in args.phases:
        tag = "repeat-" if phase.startswith("repeat-") else ""
        if phase.endswith("stress"):
            publish_stress(tag)
        elif phase.endswith("training"):
            publish_training(tag)
        else:
            publish_visits(tag)
        print("Verified", phase)
