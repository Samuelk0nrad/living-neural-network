"""Post-train on generated menus and serialize numeric checkpoints with provenance."""

import argparse
import hashlib
import json
from time import perf_counter

import numpy as np

from . import generate, scoring, spec


def load_data(init, split, fingerprint):
    path = generate.folder(init) / (split + ".npz")
    metadata = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as file:
        data = dict(file)
    settings = metadata["settings"]
    if (init, split, fingerprint, generate.digest(data)) != (
        settings["init"],
        settings["split"],
        settings["model"],
        metadata["sha256"],
    ):
        raise ValueError("Different source checkpoint, data or split")
    h, menu, y = (data[key] for key in ("history", "menu", "rewards"))
    if (
        h.shape != (metadata["rows"], spec.PAST, len(spec.FIELDS))
        or menu.shape != (len(h), spec.WIDTH, len(spec.COLUMNS))
        or y.shape != menu.shape[:2]
        or not all(np.isfinite(v).all() for v in (h, menu, y))
    ):
        raise ValueError("Invalid training data")
    return (h, menu, y), metadata


def constant(menu, rewards, *, extended=False):
    """Tune one weight with no dependence on the particular command or history."""
    p, c = scoring.endpoints(menu)
    best = np.where(menu[..., 0], rewards, -np.inf).max(1)
    costs = []
    grid = range(-100, 201) if extended else range(101)
    for k in grid:
        w = k / 100
        selected = scoring.choose(menu, (1 - w) * p + w * c)
        costs.append(float((best - rewards[np.arange(len(menu)), selected]).mean()))
    return {"weight": np.array(grid[np.argmin(costs)] / 100)}, costs


def schedule(seed, n):
    rng = np.random.default_rng(seed)
    h = hashlib.sha256()
    for _ in range(8):
        h.update(rng.permutation(n).astype("<i8").tobytes())
    return h.hexdigest()


def targets(init, case, data, source):
    """Substitute only the two outcome labels used by the endpoint comparison."""
    h, menu, y = data
    path = generate.folder(init) / "tails.npz"
    info = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as file:
        if (info["init"], info["source"], info["rows"], info["sha256"]) != (
            init,
            source,
            len(h),
            generate.digest(file),
        ):
            raise ValueError("Stale or corrupt replanning labels")
        if str(file["source"]) != source:
            raise ValueError("Replanning labels need the same histories and menus")
        indices = file["indices"]
        expected = np.stack([scoring.choose(menu, x) for x in scoring.endpoints(menu)], axis=1)
        if indices.dtype.kind not in "iu" or not np.array_equal(indices, expected):
            raise ValueError("Replanning labels refer to different proposed choices")
        values = file["return" + str(scoring.PLANS[case])]
    if (
        not np.isfinite(values).all()
        or values.shape != indices.shape
        or not np.array_equal(values[indices[:, 0] == indices[:, 1], 0], values[indices[:, 0] == indices[:, 1], 1])
    ):
        raise ValueError("Inconsistent replanning outcomes")
    labels = np.zeros_like(y)
    labels[np.arange(len(y))[:, None], indices] = values
    return (h, menu, labels), generate.digest({"labels": labels})


def save(init, case, weights, info):
    if not weights or not all(v.dtype.kind in "fiu" and np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Expected finite numeric weights only")
    path = scoring.path(init, case)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream, **weights)
    tmp.replace(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    info.update(stored=sum(x.size for x in weights.values()), sha256=sha)
    tmp.write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
    tmp.replace(path.with_suffix(".json"))
    check = scoring.load(init, case, info["base"])[0]
    for key, value in weights.items():
        np.testing.assert_array_equal(check.weights[key], value)


def train(init, cases, device, resume):
    _, base = spec.base(init)
    variants = [k for k in cases if k not in scoring.CONSTANTS]
    if variants:
        data, source = load_data(init, "post", base)
        order = schedule(init, len(data[0]))
    for case in cases:
        info = {"init": init, "case": case, "base": base, "revision": 1}
        if case in scoring.CONSTANTS:
            (_, menu, y), tuning = load_data(init, "tune", base)
            info.update(data=tuning["sha256"], rows=len(menu), device="cpu", updates=0)
        else:
            module, name = scoring.method(case)
            inputs = data
            if case in scoring.PLANS:
                inputs, info["target_sha256"] = targets(init, case, data, source["sha256"])
            info.update(
                data=source["sha256"],
                rows=len(inputs[0]),
                device=device,
                schedule=order,
                updates=module.EPOCHS * len(inputs[0]) // module.BATCH,
            )
        file = scoring.path(init, case)
        if resume and file.exists() and file.with_suffix(".json").exists():
            stored = json.loads(file.with_suffix(".json").read_text())
            if not all(stored[k] == v for k, v in info.items()):
                raise ValueError("Different source or updates in checkpoint")
            scoring.load(init, case, base)
            continue
        t = perf_counter()
        if case in scoring.CONSTANTS:
            weights, info["costs"] = constant(menu, y, extended=case == "extended")
        else:
            weights = module.fit(name, *inputs, seed=init, device=device)
        info["seconds"] = perf_counter() - t
        save(init, case, weights, info)
        print(init, case, info["sha256"], round(info["seconds"], 3), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inits", nargs="+", type=int, default=spec.FITS, choices=spec.FITS)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=(*scoring.CONSTANTS, *scoring.LEARNED, *scoring.PLANS),
        default=[*scoring.CONSTANTS, *scoring.LEARNED],
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if any(k not in scoring.CONSTANTS for k in args.cases):
        import torch

        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
    for seed in args.inits:
        train(seed, args.cases, args.device, args.resume)
