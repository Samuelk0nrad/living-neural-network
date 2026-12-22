"""Evaluate short choices on fixed histories and exactly average evidence permutations."""

import argparse
import json
from itertools import product

import numpy as np

from .. import screen
from ..adaptation import results
from ..decisions import audit
from . import common, generate, scoring, spec, visits

BODIES = common.P.BODIES
MAIN = screen.BODIES
EXTRA = tuple(k for k in BODIES if k not in MAIN)
SHAPE = (len(BODIES), len(audit.DELAYS), common.P.LIVES, len(audit.CHECKS))
DRAWS = results.resample(spec.FITS, common.P.allocation[2])
ALL = (*visits.BASELINES, "extended", *scoring.LEARNED, *scoring.PLANS)
PAIRS = {
    "switch-value": ("switch-win", "switch-nohistory"),
    "sequence-value": ("sequence-pool", "sequence-error"),
    "sequence-margin": ("sequence-margin-pool", "sequence-value"),
    "relative-regret": ("relative-regret-shared", "relative-action"),
    "relative-action": ("relative-shared",),
    "relative-direction": ("extended", "relative-residual", "relative-regret"),
    "relative-residual": ("extended", "relative-regret"),
    "switch-replan2": ("switch-value",),
    "switch-replan10": ("switch-value", "switch-replan2"),
}
DATA = spec.FOLDER / "data"


def cycle(x, distance):
    """Assign every history to every start in its block, preserving current menus."""
    return np.roll(x.reshape(*SHAPE, *x.shape[1:]), distance, axis=2).reshape(x.shape)


def score(rule, history, menu):
    if rule.case in ("original", "prior", *scoring.CONSTANTS):
        return np.tile(rule.index(history, menu), (SHAPE[2], 1))
    # Replacing histories across starts has no fixed points except at zero.
    return np.stack([rule.index(cycle(history, i), menu) for i in range(SHAPE[2])])


def assignment(p, q, actual):
    """Mean cost after permuting binary actions among comparable disagreements only."""
    active = p != q
    number = np.zeros(len(p))
    count = np.zeros(len(p))
    for k in range(SHAPE[2]):
        number += cycle(active & (actual == q), k)
        count += cycle(active, k)
    return number / count.clip(min=1)


def projections(data, rules, *, include_cross=True):
    h, menu = data["history"], data["menu"]
    if h.shape != (np.prod(SHAPE), spec.PAST, len(spec.FIELDS)) or menu.shape != (
        len(h),
        spec.WIDTH,
        len(spec.COLUMNS),
    ):
        raise ValueError("Incomplete history or menu")
    if data["rewards"].shape != menu.shape[:2] or not np.isin(menu[..., 0], (0, 1)).all():
        raise ValueError("Invalid reward dimensions or proposal mask")
    for field in ("cross", "live") if include_cross else ("live",):
        index = data[field]
        if index.shape != (len(h),) or index.dtype.kind not in "iu" or np.any((index < 0) | (index >= spec.WIDTH)):
            raise ValueError("Invalid selected index")
    offered = menu[..., 0] == 1
    counts = 19 + 2 * (np.asarray(audit.CHECKS) % 2)
    if not np.array_equal(offered, np.arange(spec.WIDTH) < np.tile(counts, len(h) // len(counts))[:, None]):
        raise ValueError("Invalid proposal mask")
    if not all(np.isfinite(a).all() for a in (h, menu, data["rewards"])):
        raise ValueError("Invalid measurements")
    selected = {name: score(rule, h, menu) for name, rule in rules.items()}
    if include_cross:
        selected["fit-cross"] = np.tile(data["cross"], (SHAPE[2], 1))
    rows = np.arange(len(h))
    if not all(
        chosen.shape == (SHAPE[2], len(h))
        and chosen.dtype.kind in "iu"
        and np.all((0 <= chosen) & (chosen < spec.WIDTH))
        and offered[rows, chosen].all()
        for chosen in selected.values()
    ):
        raise ValueError("Invalid selected index")
    if not np.array_equal(selected["original"][0], data["live"]):
        raise ValueError("Frozen driver mismatch")
    # Scoring functions above have no access to the payoff array.
    measured = data["rewards"]
    gap = np.where(offered, measured, -np.inf).max(1)[:, None] - measured
    p, q = selected["prior"][0], selected["original"][0]
    costs = {}
    for case, indices in selected.items():
        realized = gap[rows, indices]
        actual = indices[0]
        # Exact zero change when every reassignment returned the same choice.
        shuffled = realized[0] + (realized - realized[0]).mean(0)
        record = {"cost": realized[0], "shuffle": shuffled, "index": actual}
        if case.startswith("switch-") or case == "recent":
            if not np.all((actual == p) | (actual == q)):
                raise ValueError("Endpoint decision selected another command")
            w = assignment(p, q, actual)
            record["assignment"] = (1 - w) * gap[rows, p] + w * gap[rows, q]
        costs[case] = record
    return costs


def evaluate(tapes, weights, cases=ALL):
    blocks = []
    for pos, init in enumerate(spec.FITS):
        sample = {key: value[pos] for key, value in tapes.items()}
        rules = {case: scoring.Rule(case, weights[init, case]) for case in cases if case != "fit-cross"}
        blocks.append(projections(sample, rules))
    return {
        case: {key: np.stack([r[case][key] for r in blocks]).reshape(len(blocks), *SHAPE) for key in blocks[0][case]}
        for case in cases
    }


def group(costs, bodies, *, draws=DRAWS, pairs=PAIRS):
    pos = [BODIES.index(k) for k in bodies]
    selected = {k: {m: x[:, pos] for m, x in fields.items()} for k, fields in costs.items()}
    mean = lambda x: x.mean(axis=(1, 2, 3, 4))
    driver, prior = selected["original"], selected["prior"]
    table = {}
    for case, block in selected.items():
        x = block["cost"]
        by_fit = mean(x)
        delta = x - driver["cost"]
        rows = {}
        for ref in dict.fromkeys(("original", "prior", "fixed", "fit-cross", *pairs.get(case, ()))):
            if ref in selected and ref != case:
                rows[ref] = results.estimate(by_fit - mean(selected[ref]["cost"]), draws)
        for test in ("shuffle", "assignment"):
            if test in block:
                rows[test] = results.estimate(by_fit - mean(block[test]), draws)
        table[case] = {
            "mean": float(by_fit.mean()),
            "by_fit": by_fit.tolist(),
            "zero": int(np.sum(x == 0)),
            "same": int(np.sum(block["index"] == driver["index"])),
            "third": int(np.sum((block["index"] != driver["index"]) & (block["index"] != prior["index"]))),
            "helped": int(np.sum(delta < 0)),
            "hurt": int(np.sum(delta > 0)),
            "saved": float(-delta[delta < 0].sum()),
            "lost": float(delta[delta > 0].sum()),
            "body": {name: float(x[:, j].mean()) for j, name in enumerate(bodies)},
            "timing": {str(t): float(x[:, :, j].mean()) for j, t in enumerate(audit.DELAYS)},
            "omitting": {name: float(np.delete(delta, j, axis=1).mean()) for j, name in enumerate(bodies)},
            "shuffle": float(block["shuffle"].mean()),
            "contrasts": rows,
        }
        if "assignment" in block:
            table[case]["assignment"] = float(block["assignment"].mean())
    if tuple(bodies) == MAIN and set(visits.NOMINATED) <= table.keys():
        corrected = results.holm({k: table[k]["contrasts"]["original"]["p"] for k in visits.NOMINATED})
        for case, p in corrected.items():
            row = table[case]
            row["holm"] = p
            row["pass"] = results.reliable(row["contrasts"]["original"]) and p <= 0.05
    return table


def read_cache(cases):
    runs = [common.load(i) for i in spec.FITS]
    tapes = {k: np.stack([row[k] for row in runs]) for k in runs[0]}
    weights, info = {}, []
    for init in spec.FITS:
        digest = spec.base(init)[1]
        for case in cases:
            if case == "fit-cross":
                continue
            rule, _ = scoring.load(init, case, digest)
            weights[init, case] = rule.weights
            if rule.weights:
                record = json.loads(scoring.path(init, case).with_suffix(".json").read_text())
                info.append(record)
    return tapes, weights, info


def serialize(weights):
    return {f"{i}/{case}/{name}": v for (i, case), params in weights.items() for name, v in params.items()}


def load_weights(raw, cases):
    weights = {(i, k): {} for i, k in product(spec.FITS, cases) if k != "fit-cross"}
    for key, value in raw.items():
        i, case, field = key.split("/")
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite parameters")
        weights[int(i), case][field] = value
    return weights


def summarize(tapes, weights, cases=ALL):
    costs = evaluate(tapes, weights, cases)
    return {groupname: group(costs, bodies) for groupname, bodies in (("main", MAIN), ("transfer", EXTRA))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=ALL, default=ALL)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    cases = tuple(dict.fromkeys((*visits.BASELINES, *args.cases)))
    arrays, params, records = read_cache(cases)
    if args.publish:
        if cases != ALL:
            parser.error("Publish all registered comparisons together")
        DATA.mkdir(parents=True, exist_ok=True)
        for filename, obj in (("decisions", arrays), ("weights", serialize(params))):
            np.savez_compressed(DATA / f"{filename}.npz", **obj)
            print(filename, generate.digest(obj))
    result = summarize(arrays, params, cases)
    for k in cases:
        row = result["main"][k]
        contrast = row["contrasts"].get("original", {})
        print(
            f"{k:26s} {row['mean']:.7f} {row['shuffle']:.7f} {result['transfer'][k]['mean']:.7f}",
            contrast.get("lower"),
            row.get("holm"),
            row.get("pass"),
        )
    (spec.CACHE / "choices.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
