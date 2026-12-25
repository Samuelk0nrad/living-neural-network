"""Freeze a list of policies before requesting the two independently written tests."""

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np

from ...watch.experiment import MODELS
from ..proposals import spec
from ..trust import archive as rank_archive
from ..trust import installed as previous
from ..trust import portable, scoring
from . import archive, blind, cohort, coverage, duration, external

ROOT = cohort.FOLDER / "blind"
SEAL = ROOT / "panel.json"
BUNDLE = Path(__file__).with_name("blind_bodies.py")
SOURCE = "dbfbea4b86778b87899df76f52839c8ca67ad9ba596667be77e17737a0004ca4"
FITS = cohort.FITS
BODIES = (0, 1)
FIRST = (1360000, 1370000)
DELAYS = (0, 40)
FIELDS = (*blind.FIELDS, *blind.ACTIVE)
CASES = (*blind.CONTROLS, *blind.MENUS, *coverage.ALL, *coverage.FOLLOWUP)
CANDIDATE = "lag"
REFERENCES = ("parent", "idle")


def starts(i, index):
    if i not in FITS or index not in BODIES:
        raise ValueError("Unregistered fit or hidden body")
    first = FIRST[index] + 8 * FITS.index(i)
    return tuple(range(first, first + 8))


def path(i):
    if i not in FITS:
        raise ValueError("Unregistered hidden body visit")
    return ROOT / f"{i}.npz"


def _controller(case, i):
    """Rank has two parameter sets. Record both and the original combined identity."""
    if case in blind.CONTROLS:
        return None, {"control": case}
    if case == "rank":
        seed = duration.rank(i)
        net, combined = spec.rank(seed)
        _, base = portable.checkpoint(seed, "original")
        head = rank_archive.identity(net.rule.weights)
        if combined != scoring.key(base, "rank", head):
            raise ValueError("Unrecognized relative rank weights")
        return net, {"seed": seed, "base_sha256": base, "head_sha256": head, "sha256": combined}
    if case == "fit460":
        handle = MODELS["candidate"]
        digest = archive.digest(handle.path)
        settings = {
            "kind": "centered",
            "calibration": "p0.001",
            "menu_type": "budget",
            "sampling": "radius-square",
            "ticks": 4,
            "immediate": True,
            "cautious": False,
            "reward_history": None,
            "research_id": None,
            "gpu_spec": None,
        }
        if digest != previous.HASHES[previous.DEFAULT] or any(getattr(handle, k) != v for k, v in settings.items()):
            raise ValueError("Unrecognized Fit 460 controller")
        return handle, {"seed": 460, "sha256": digest, "settings": settings}
    return coverage.model(case, i), {"seed": i, "sha256": archive.digest(coverage.path(case, i))}


def identities(i):
    return {k: _controller(k, i)[1] for k in CASES}


def panel():
    """No body import or test information needed to generate the commitment."""
    return {
        "version": 1,
        "bundle_sha256": SOURCE,
        "cases": list(CASES),
        "controllers": {str(i): identities(i) for i in FITS},
        "starts": {str(i): [list(starts(i, b)) for b in BODIES] for i in FITS},
        "delay_ms": list(DELAYS),
        "fields": list(FIELDS),
        "score": "reward",
        "packets": 500,
        "interval_ms": 40,
        "menu_ms": 80,
        "random_stream": blind.RANDOM_TAPE,
        "primary": [[b, CANDIDATE, k] for b, k in product(BODIES, REFERENCES)],
        "resample_seed": 12009,
        "resamples": 20000,
    }


def freeze():
    if BUNDLE.exists() or any(ROOT.glob("*.npz")):
        raise ValueError("Only freeze before receipt of the bodies and trials")
    text = json.dumps(panel(), sort_keys=True, indent=2, allow_nan=False) + "\n"
    ROOT.mkdir(parents=True, exist_ok=True)
    with SEAL.open("x") as f:
        f.write(text)
    print("Frozen panel", archive.digest(SEAL))


def verify():
    if SEAL.read_text() != json.dumps(panel(), sort_keys=True, indent=2, allow_nan=False) + "\n":
        raise ValueError("Panel, controller or protocol changed since the commitment")
    return archive.digest(SEAL)


def _factory():
    if archive.digest(BUNDLE) != SOURCE:
        raise ValueError("Test implementation does not match the preregistered source")
    module = import_module(".blind_bodies", __package__)
    if Path(module.__file__).resolve() != BUNDLE.resolve():
        raise ValueError("Unexpected body implementation path")
    return module.make


def metadata(i, seal):
    return {
        "seed": i,
        "source": SOURCE,
        "panel": seal,
        "starts": [starts(i, b) for b in BODIES],
        "bodies": BODIES,
        "cases": CASES,
        "delays": DELAYS,
        "fields": FIELDS,
    }


def _trial(job):
    case, i, b, d, identity, size = job
    controller, record = _controller(case, i)
    if record != identity:
        raise ValueError("A controller changed during data collection")
    factory = _factory()

    def checked(index, seed):
        body = factory(index, seed)
        if (len(body.observation), body.motors) != size:
            raise ValueError("Port counts differ across starts")
        return body

    return blind.score(checked, b, case, controller, starts(i, b), d, include_active=True)


def check(i, seal, data):
    meta = metadata(i, seal)
    if set(data) != {*meta, "values", "initial", "actions", "sizes"}:
        raise ValueError("Incomplete or unexpected panel fields")
    for k, expected in meta.items():
        if not np.array_equal(data[k], expected) or data[k].dtype != np.asarray(expected).dtype:
            raise ValueError("Wrong panel metadata for " + k)
    sizes = data["sizes"]
    if sizes.shape != (2, 2) or sizes.dtype != np.int64 or (sizes < 1).any():
        raise ValueError("Unexpected hidden port counts")
    check_visits(data, len(CASES))
    _check_references(i, sizes, data)


def check_visits(data, count):
    """Apply the same physical and pairing checks to any separately frozen file."""
    shape = (count, 2, 2, 8)
    rows = data["values"]
    if rows.shape != (*shape, len(FIELDS)) or rows.dtype != np.float64 or not np.isfinite(rows).all():
        raise ValueError("Missing or invalid visits")
    reward, late, events, power, ticks, total = np.moveaxis(rows, -1, 0)
    if (
        (np.abs(reward) > 1.0000001).any()
        or (np.abs(late) > 1.0000001).any()
        or (np.abs(2 * reward - late) > 1.0000001).any()
        or (power < 0).any()
        or (power > 1.0000001).any()
        or (events < 0).any()
        or (events % 1).any()
        or (events > ticks).any()
        or (ticks < 1).any()
        or (ticks > 1000).any()
        or (ticks % 1).any()
        or (np.abs(total) > ticks + 1e-6).any()
        or (np.abs(1000 * reward - total) > 1000 - ticks + 1e-6).any()
    ):
        raise ValueError("Impossible reward, event count, exposure or motor effort")
    for k in ("initial", "actions"):
        ids = data[k]
        if (
            ids.shape != shape
            or ids.dtype != np.dtype("U64")
            or any(re.fullmatch("[0-9a-f]{64}", s) is None for s in ids.flat)
        ):
            raise ValueError("Missing initial reading or command identifiers")
    initial = data["initial"]
    if (initial != initial[:1, :, :1]).any():
        raise ValueError("Initial readings differ across matched visits")


def _check_references(i, sizes, data):
    rows = data["values"]
    power = rows[..., 3]
    idle = CASES.index("idle")
    if power[idle].any() or not np.array_equal(rows[idle, :, 0], rows[idle, :, 1]):
        raise ValueError("Different zero-command visits after a delay")
    for b in BODIES:
        motors = int(sizes[b, 1])
        for case in ("idle", "random"):
            j = CASES.index(case)
            for s, seed in enumerate(starts(i, b)):
                tape = (
                    np.zeros((500, motors))
                    if case == "idle"
                    else np.random.default_rng([seed, blind.RANDOM_TAPE]).uniform(-1, 1, (500, motors))
                )
                if (data["actions"][j, b, :, s] != external.fingerprint(tape)).any() or not np.allclose(
                    power[j, b, :, s], np.square(tape).mean(), atol=1e-12, rtol=0
                ):
                    raise ValueError("Different physical reference tape")


def read(i, seal):
    with np.load(path(i), allow_pickle=False) as raw:
        data = dict(raw)
    check(i, seal, data)
    return data


def measure(pool, i, seal, make):
    # The extra, untouched instances merely establish the public dimensions.
    probes = [make(b, starts(i, b)[0]) for b in BODIES]
    sizes = np.asarray([[len(v.observation), v.motors] for v in probes], dtype=np.int64)
    ids = json.loads(SEAL.read_text())["controllers"][str(i)]
    jobs = ((k, i, b, d, ids[k], tuple(sizes[b])) for k, b, d in product(CASES, BODIES, DELAYS))
    trials = list(pool.map(_trial, jobs))
    data = {k: np.asarray(v) for k, v in metadata(i, seal).items()}
    data["sizes"] = sizes
    for k, values in zip(("values", "initial", "actions"), zip(*trials, strict=True), strict=True):
        data[k] = np.stack(values).reshape(len(CASES), 2, 2, *values[0].shape)
    check(i, seal, data)
    return data


def collect(pool, i, seal, *, replay, resume):
    target = path(i)
    if replay and resume:
        raise ValueError("A replay always starts from scratch")
    if target.exists() and not replay:
        if not resume:
            raise FileExistsError(target)
        read(i, seal)
        return
    original = read(i, seal) if replay else None
    data = measure(pool, i, seal, _factory())
    if archive.digest(SEAL) != seal:
        raise ValueError("Panel changed while scoring")
    if replay:
        for k, values in data.items():
            np.testing.assert_array_equal(values, original[k], err_msg="Different hidden replay for " + k)
    else:
        archive.output(target, **data)
    print("Replayed" if replay else "Measured", "sealed tasks", i, flush=True)


def validate():
    seal = verify()
    files = {path(i) for i in FITS}
    if set(ROOT.glob("*.npz")) != files or archive.digest(BUNDLE) != SOURCE:
        raise ValueError("Incomplete or altered blind experiment")
    sizes = [read(i, seal)["sizes"] for i in FITS]
    if (np.stack(sizes) != sizes[0]).any():
        raise ValueError("Interface changed across starts")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted({SEAL, *files})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("freeze", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.resume and not args.evaluate):
        parser.error("Use positive jobs, distinct fits and --resume only with --evaluate")
    if args.freeze:
        if tuple(args.fits) != FITS:
            parser.error("All fits must be frozen together")
        freeze()
        return
    seal = verify()
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, seal, replay=args.replay, resume=args.resume)


if __name__ == "__main__":
    main()
