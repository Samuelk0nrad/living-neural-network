"""Train the proposal networks without altering the frozen dynamics and ranking models."""

import argparse
import hashlib
import json
from functools import lru_cache
from importlib import import_module
from time import perf_counter

import numpy as np

from ..trust import generate, scoring
from . import dataset, spec

PRIMARY = ("direct-select", "refine-slope", "hybrid-utility")
LEARNED = ("direct-select", "hybrid-utility", "direct-static", "hybrid-static")
CASES = ("baseline", *PRIMARY, "uniform", "corners", "solo", "direct-static", "hybrid-static")
FOLDER = spec.DATA / "weights"


def source(case):
    return "direct-select" if case == "solo" else case


def file(init, case):
    return FOLDER / f"{source(case)}-{init}.npz"


def metadata(init, case):
    return json.loads(file(init, case).with_suffix(".json").read_text())


def schedule(init):
    from .direct import batches

    h = hashlib.sha256()
    updates = 0
    for i, rows, noise in batches(init, [8192, 16384, 8192], [1, 2, 3]):
        h.update(bytes([i]))
        h.update(rows.tobytes())
        h.update(noise.tobytes())
        updates += 1
    if updates != 1024:
        raise ValueError("Unexpected post-training budget")
    return h.hexdigest()


def key(init, case, w):
    return scoring.key(spec.rank(init)[1], case, generate.digest(w))


def count(w):
    return sum(v.size for k, v in w.items() if k not in ("mean", "scale"))


def fit(init, cases, device, resume, *, replay=False):
    import torch

    if init not in spec.FITS or not set(cases) <= set(LEARNED):
        raise ValueError("Use the designated training fits")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    FOLDER.mkdir(parents=True, exist_ok=True)
    data = dataset.load(init, "train")
    meta = json.loads(dataset.path(init, "train").with_suffix(".json").read_text())
    stream = schedule(init)
    for case in cases:
        out = file(init, case)
        record = out.with_suffix(".json")
        expected = {
            "init": init,
            "case": case,
            "inputs": meta["sha256"],
            "rank": spec.rank(init)[1],
            "schedule": stream,
            "updates": 1024,
            "epochs": 8,
            "batch": 256,
            "device": device,
        }
        if resume and out.exists() and record.exists():
            row = json.loads(record.read_text())
            if any(row[k] != v for k, v in expected.items()):
                raise ValueError("Different training prescription")
            load(init, case)
            continue
        model = import_module("." + case.partition("-")[0], package=__package__)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        w = model.fit(case, data, seed=init, device=device)
        row = dict(
            **expected,
            seconds=perf_counter() - start,
            sha256=generate.digest(w),
            parameters=count(w),
            peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        )
        if replay:
            load(init, case)
            saved = metadata(init, case)
            if any(saved[k] != v for k, v in row.items() if k not in ("seconds", "peak_bytes")):
                raise ValueError(f"Different weights or data on replay for {init} {case}")
            print("Matched", init, case, row["sha256"], flush=True)
            continue
        with out.with_suffix(".part").open("wb") as streamfile:
            np.savez(streamfile, **w)
        out.with_suffix(".part").replace(out)
        record.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
        load.cache_clear()
        load(init, case)
        print(init, case, row["parameters"], round(row["seconds"], 3), row["sha256"], flush=True)


@lru_cache(maxsize=128)
def load(init, case):
    if init not in spec.FITS or case not in CASES:
        raise ValueError("Unknown frozen proposal model")
    if source(case) not in LEARNED:
        return {}, key(init, case, {})
    out = file(init, case)
    meta = metadata(init, case)
    with np.load(out, allow_pickle=False) as data:
        w = dict(data)
    if (
        not w
        or any(not np.isfinite(a).all() for a in w.values())
        or (
            meta["init"],
            meta["case"],
            meta["rank"],
            meta["sha256"],
            meta["parameters"],
            meta["updates"],
            meta["batch"],
            meta["epochs"],
        )
        != (init, source(case), spec.rank(init)[1], generate.digest(w), count(w), 1024, 256, 8)
    ):
        raise ValueError("Different proposal weights, budget or base model")
    for a in w.values():
        a.setflags(write=False)
    return w, key(init, case, w)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inits", nargs="+", type=int, default=spec.FITS)
    p.add_argument("--cases", nargs="+", choices=LEARNED, default=LEARNED)
    p.add_argument("--device", default="cuda")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = p.parse_args()
    for init in args.inits:
        fit(init, args.cases, args.device, args.resume, replay=args.replay)
