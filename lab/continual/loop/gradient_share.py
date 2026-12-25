"""Fixed-weight agreement between independent Lag lives. Only collection needs Torch."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace

import numpy as np

from . import archive, cohort, coverage, coverage_curves

ROOT = cohort.FOLDER / "gradient-share"
FILE = ROOT / "visits.npz"
FIT = 1240
POINTS = (("parent", 0), ("lag", 512), ("lag", 1024))
STAGES = ("parent", "lag_512", "lag")
AUXILIARY = (0.0, 0.065)
MODES = ("off", "normal")
STREAM = 7700001
SEED = 7700002
RESAMPLES = 20000
BATCH = 80
PARAMETERS = 101640
SLOTS = np.arange(12 * 16).reshape(-1, 8)[:, :4]
GROUPS, WINDOWS = SLOTS.shape
PANEL = (len(POINTS), len(AUXILIARY))
FIELDS = {
    "gram": (np.float64, (*PANEL, GROUPS, GROUPS)),
    "energy": (np.float64, (*PANEL, GROUPS, WINDOWS)),
    "draws": (np.uint8, (GROUPS, WINDOWS, 32)),
    "gradients": (np.uint8, (*PANEL, 32)),
}


def recipes():
    cfg = coverage.schedule("lag", FIT)
    sizes = cfg.batches()
    if (
        coverage_curves.FIT != FIT
        or coverage.setting("lag") != {"case": "lag", "version": 1, "windows": WINDOWS}
        or (cfg.batch, cfg.steps, cfg.updates, cfg.auxiliary, cfg.bound, cfg.clock)
        != (BATCH, 64, 1024, 0.065, 4, "online")
        or len(sizes) != 16
        or any(sizes[j % len(sizes)] != (8, 2, 12) for j in SLOTS.flat)
    ):
        raise ValueError("Lag training schedule changed")
    return tuple(replace(cfg, stream=STREAM, auxiliary=a) for a in AUXILIARY)


def metadata():
    paths = [coverage_curves.path(*p) for p in POINTS]
    for point in POINTS:
        if coverage_curves.model(*point).count != PARAMETERS:
            raise ValueError("Unexpected CPU model size")
    return {
        "version": 1,
        "fit": FIT,
        "stages": STAGES,
        "steps": [step for _, step in POINTS],
        "sources": [str(p.relative_to(cohort.FOLDER)) for p in paths],
        "weights": [archive.digest(p) for p in paths],
        "parameters": PARAMETERS,
        "measurement": "cpu-float32-after-backward-before-global-clip-float64-products",
        "threads": 1,
        "flush_denormal": True,
        "modes": MODES,
        "auxiliary": AUXILIARY,
        "recipes": [json.dumps(asdict(cfg), sort_keys=True) for cfg in recipes()],
        "setting": json.dumps(coverage.setting("lag"), sort_keys=True),
        "slots": SLOTS,
        "seeds": STREAM * 100000 + SLOTS,
        "bootstrap_seed": SEED,
        "resamples": RESAMPLES,
    }


def draw_digest(rig):
    """Hash the exogenous tensor draws. The model-dependent boundary lives in Windows.entry."""
    import torch

    h = hashlib.sha256()
    for key, value in sorted(vars(rig).items()):
        if torch.is_tensor(value):
            a = value.detach().numpy()
            h.update(f"{key} {a.dtype.str} {a.shape}\n".encode())
            h.update(a.tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8)


def probe(weights, cfg, slots=SLOTS):
    """No step or global clipping. Each checkpoint acts on its own evolving body."""
    import torch

    from .cell import Loop
    from .rigs import Windows

    net = Loop(weights.width, attention=weights.attention, change=weights.change, time_feature=weights.time_feature)
    params = tuple(net.parameters())
    with torch.no_grad():
        for p, a in zip(params, weights.arrays, strict=True):
            p.copy_(torch.from_numpy(a.copy()))
    # train.fit uses one Windows object per layout. Windows._draw reseeds every
    # slot with 100000 * stream + j. At j % 8 == 0 it discards all state and
    # starts a new Rig. With frozen weights, the intervening ordinary slots
    # cannot affect any rig. Keep the original slot numbers, including gaps.
    batch = Windows(net, replace(cfg, sensors=8, motors=2, variety=12), coverage.setting("lag"))
    sums = np.zeros((len(slots), weights.count), dtype=np.float64)
    energy = np.empty(slots.shape)
    draws = np.empty((*slots.shape, 32), dtype=np.uint8)
    behavior = np.empty((*slots.shape, 4), dtype=np.float32)
    digest = hashlib.sha256()
    for (group, offset), j in np.ndenumerate(slots):
        previous = batch.rig
        stats = batch(int(j))
        if (
            batch.last != j
            or torch.random.default_generator.initial_seed() != 100000 * cfg.stream + j
            or (batch.rig is previous) != (offset > 0)
            or (batch.entry is None) != (offset == WINDOWS - 1)
        ):
            raise ValueError("Lag rig or boundary sequence changed")
        entry = batch.entry
        if entry is not None and any(x.requires_grad for x in (*entry.world, *entry[1:])):
            raise ValueError("Gradient crossed a window boundary")
        draws[group, offset] = draw_digest(batch.rig)
        behavior[group, offset] = stats.detach().numpy()[[0, 1, 2, 4]]
        if not torch.isfinite(stats).all() or any(p.grad is None for p in params):
            raise ValueError("Invalid training window or missing parameter gradient")
        g = np.concatenate([p.grad.detach().numpy().ravel() for p in params]).astype(np.float64)
        if not np.isfinite(g).all():
            raise ValueError("Nonfinite gradient")
        digest.update(g.tobytes())
        sums[group] += g
        energy[group, offset] = np.einsum("i,i->", g, g)
    if any(not np.array_equal(p.detach().numpy(), a) for p, a in zip(params, weights.arrays, strict=True)):
        raise ValueError("Probe changed the checkpoint")
    gram = np.einsum("ik,jk->ij", sums, sums, optimize=False)
    return gram, energy, np.frombuffer(digest.digest(), dtype=np.uint8), draws, behavior


def measure():
    import torch

    torch.set_num_threads(1)
    if not torch.set_flush_denormal(True):
        raise RuntimeError("CPU does not support Lag training's denormal handling")
    data = {k: np.empty(shape, dtype) for k, (dtype, shape) in FIELDS.items()}
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(FIT)
        for i, point in enumerate(POINTS):
            weights = coverage_curves.model(*point)
            for m, cfg in enumerate(recipes()):
                print(f"{STAGES[i]} auxiliary={cfg.auxiliary}", flush=True)
                gram, energy, digest, draws, behavior = probe(weights, cfg)
                if i == m == 0:
                    data["draws"][:] = draws
                elif not np.array_equal(data["draws"], draws):
                    raise ValueError("Different exogenous worlds across conditions")
                if m == 0:
                    reference = behavior
                elif not np.array_equal(reference, behavior):
                    raise ValueError("Auxiliary loss changed the forward trajectory")
                data["gram"][i, m] = gram
                data["energy"][i, m] = energy
                data["gradients"][i, m] = digest
    return data


def check(data):
    for key, (dtype, shape) in FIELDS.items():
        a = data[key]
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"Invalid gradient archive field {key}")
    for key in ("draws", "gradients"):
        rows = data[key].reshape(-1, 32)
        if not rows.any(axis=1).all() or len({a.tobytes() for a in rows}) != len(rows):
            raise ValueError(f"Missing or duplicated {key} digest")
    gram, energy = data["gram"], data["energy"]
    if (energy < 0).any() or (energy.sum(axis=(-2, -1)) <= 0).any() or not np.array_equal(gram, gram.swapaxes(-1, -2)):
        raise ValueError("Invalid gradient energies or asymmetric group products")
    # The squared norm of each group sum lies between triangle inequality
    # bounds computed from the four individual lengths, including cancellation.
    diagonal = np.diagonal(gram, axis1=-2, axis2=-1)
    lengths = np.sqrt(energy)
    total = lengths.sum(axis=-1)
    lower = np.maximum(0, 2 * lengths.max(axis=-1) - total) ** 2
    tolerance = 1e-10 * total**2
    if (
        (diagonal < 0).any()
        or (diagonal < lower - tolerance).any()
        or (diagonal > total**2 + tolerance).any()
        or (np.linalg.eigvalsh(gram)[..., 0] < -tolerance.max(axis=-1)).any()
    ):
        raise ValueError("Inconsistent gradient group products")


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def read():
    meta = metadata()
    with np.load(FILE, allow_pickle=False) as files:
        if set(files.files) != {*meta, *FIELDS} or any(not same(files[k], v) for k, v in meta.items()):
            raise ValueError("Different gradient protocol, schedules or checkpoints")
        data = {k: files[k] for k in FIELDS}
    check(data)
    return data


def validate():
    if set(ROOT.rglob("*.npz")) != {FILE}:
        raise ValueError("Unexpected gradient diagnostic inventory")
    read()
    return {str(FILE.relative_to(cohort.FOLDER)): archive.digest(FILE)}


def collect(*, replay=False):
    if replay:
        expected = read()
    elif FILE.exists():
        raise FileExistsError(FILE)
    elif not coverage_curves.path("lag", 512).exists():
        coverage_curves.model("lag", 512, save=True)
    meta = metadata()
    data = measure()
    check(data)
    if any(not same(meta[k], v) for k, v in metadata().items()):
        raise ValueError("Gradient inputs changed during collection")
    if replay:
        for key in FIELDS:
            if not same(expected[key], data[key]):
                raise ValueError(f"Gradient replay differs in {key}")
    else:
        archive.output(FILE, **meta, **data)
    return validate()


def resamples():
    """Multiplicity of each original group in each paired bootstrap draw."""
    ids = np.random.default_rng(SEED).integers(GROUPS, size=(RESAMPLES, GROUPS))
    counts = np.zeros_like(ids)
    np.add.at(counts, (np.arange(RESAMPLES)[:, None], ids), 1)
    return counts


def shares(gram, energy, counts):
    """Mean cross-group dot product over mean individual squared norm."""
    # Zero the diagonal *before* weighting. Two copies of the same original
    # group contribute no pairs, even between distinct windows in those copies.
    cross = gram.copy()
    np.fill_diagonal(cross, 0)
    n = counts.sum(axis=1)
    w = energy.shape[1]
    pairs = (n**2 - (counts**2).sum(axis=1)) * w**2
    total = np.einsum("bi,ij,bj->b", counts, cross, counts, optimize=False)
    mean_energy = np.einsum("bi,i->b", counts, energy.sum(axis=1)) / (n * w)
    return np.divide(total, pairs * mean_energy, out=np.full(len(n), np.nan), where=(pairs > 0) & (mean_energy > 0))


def implied(s):
    return BATCH * (1 - s) / s if s is not None and 0 < s <= 1 else None


def describe(gram, energy, counts):
    point = float(shares(gram, energy, np.ones((1, len(gram)), dtype=int))[0])
    samples = shares(gram, energy, counts)
    valid = samples[np.isfinite(samples)]
    if not np.isfinite(point) or not len(valid):
        raise ValueError("No defined gradient agreement estimate")
    low, high = map(float, np.quantile(valid, (0.025, 0.975)))
    return {
        "share": point,
        "low": low,
        "high": high,
        "nonpositive": int((valid <= 0).sum()),
        "above_one": int((valid > 1).sum()),
        "undefined": len(samples) - len(valid),
        "implied": implied(point),
        "implied_low": implied(min(high, 1)) if low <= 1 else None,
        "implied_high": implied(low),
        "unbounded": low <= 0 < high,
    }


def summary():
    data = read()
    counts = resamples()
    return {
        "fit": FIT,
        "groups": GROUPS,
        "windows_per_group": WINDOWS,
        "batch": BATCH,
        "resamples": RESAMPLES,
        "records": {
            stage: {mode: describe(data["gram"][i, m], data["energy"][i, m], counts) for m, mode in enumerate(MODES)}
            for i, stage in enumerate(STAGES)
        },
    }


def results(study):
    from .tables import number, table

    rows = []
    for stage, name in zip(STAGES, ("Parent", "Lag 512", "Lag 1,024"), strict=True):
        for mode, aux in zip(MODES, AUXILIARY, strict=True):
            r = study["records"][stage][mode]
            upper = "unbounded" if r["unbounded"] else number(r["implied_high"], 0)
            interval = "—" if r["implied_low"] is None else f"[{r['implied_low']:.0f}, {upper}]"
            rows.append(
                (
                    name,
                    aux,
                    f"{r['share']:.2%} [{r['low']:.2%}, {r['high']:.2%}]",
                    number(r["implied"], 0),
                    interval,
                    r["nonpositive"],
                    r["above_one"],
                    r["undefined"],
                )
            )
    return (
        "\n\n".join(
            (
                "# How much do gradients agree across different rigs?",
                "[Protocol](device-design.md) · [Overview](README.md)",
                (
                    "Each fixed CPU checkpoint from fit 1240 acts on the same random draws in 24 independent groups. "
                    "Each group continues 80 lives over four windows with derivatives stopped between windows. "
                    "We measure all 101,640 parameter gradients after the usual internal bounds and before global clipping. "
                    "No weights change. Both loss settings keep the computation cost."
                ),
                table(
                    "Checkpoint|Auxiliary|Agreement [95% interval]|Implied batch|Batch interval|Draws ≤ 0|Draws > 1|Undefined draws",
                    rows,
                ),
                (
                    "Agreement s divides the mean dot product across different groups by the mean squared length of one window gradient. "
                    "The 20,000 bootstrap draws resample complete groups. Copies of the same original group never form pairs. "
                    "Signed estimates enter the percentiles. Draws without eligible pairs or gradient energy are undefined."
                ),
                (
                    "The implied batch 80 × (1 − s) / s assumes independent examples with equal variance. "
                    "Unequal repetition of groups can yield estimates above one. We transform only the portion of the agreement interval above zero and at most one. A dash means no admissible estimate, "
                    "and an interval reaching zero has no finite upper batch limit. "
                    "This single-fit diagnostic cannot establish that increasing batch size improves control."
                ),
            )
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(collect(replay=args.replay))
    print(results(summary()))


if __name__ == "__main__":
    main()
