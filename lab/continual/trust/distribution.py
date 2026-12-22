"""Audit how often adaptation is useful on generated and held-out histories."""

from itertools import product

import numpy as np

from . import choices, fit, generate, scenes, scoring, spec


def impact(history, menu, rewards):
    """Endpoint opportunity, including zero-impact disagreements in the denominator."""
    p, c = scoring.endpoints(menu)
    a, b = [scoring.choose(menu, s) for s in (p, c)]
    rows = np.arange(len(menu))
    y, z = rewards[rows, a], rewards[rows, b]
    best = np.where(menu[:, :, 0] > 0, rewards, -np.inf).max(1)
    valid = history[:, :, 0] == 1
    return {
        "n": len(menu),
        "disagree": int((a != b).sum()),
        "helped": int((z > y).sum()),
        "hurt": int((z < y).sum()),
        "benefit": float(np.maximum(z - y, 0).sum()),
        "harm": float(np.maximum(y - z, 0).sum()),
        "prior": float((best - y).sum()),
        "live": float((best - z).sum()),
        "motion": float((history[:, :, 6] * valid).sum()),
        "observations": int(valid.sum()),
    }


def pool(records):
    a = {k: sum(r[k] for r in records) for k in records[0]}
    if not np.isclose(a["prior"] - a["live"], a["benefit"] - a["harm"], atol=1e-8):
        raise ValueError("Inconsistent accounting of chosen actions")
    return {
        **a,
        "ratio": a["benefit"] / a["harm"] if a["harm"] else None,
        "cost_prior": a["prior"] / a["n"],
        "cost_live": a["live"] / a["n"],
        "mean_motion_rmse": a["motion"] / a["observations"] if a["observations"] else None,
    }


def collect():
    records = []
    for init, name in product(spec.FITS, ("post", "tune")):
        data, info = fit.load_data(init, name, spec.base(init)[1])
        with np.load(generate.folder(init) / (name + ".npz"), allow_pickle=False) as f:
            kinds, steps = f["kind"], f["step"]
        by_kind = {k: impact(*(a[kinds == k] for a in data)) for k in scenes.NAMES}
        by_step = {str(t): impact(*(a[steps == t] for a in data)) for t in scenes.CUTS}
        records.append(dict(**info, total=impact(*data), by_kind=by_kind, by_step=by_step))
    return records


def summarize(records, tapes):
    out = {}
    for split in ("post", "tune"):
        group = [r for r in records if r["settings"]["split"] == split]
        if [r["settings"]["init"] for r in group] != list(spec.FITS):
            raise ValueError("Missing or repeated source fit")
        out[split] = {
            "total": pool([r["total"] for r in group]),
            **{name: {k: pool([r[name][k] for r in group]) for k in group[0][name]} for name in ("by_kind", "by_step")},
        }
    bodies = np.repeat(choices.BODIES, np.prod(choices.SHAPE[1:]))
    for key, cohort in (("main", choices.MAIN), ("transfer", choices.EXTRA)):

        def summarize_group(names):
            mask = np.isin(bodies, names)
            return pool(
                [
                    impact(*(tapes[field][j, mask] for field in ("history", "menu", "rewards")))
                    for j in range(len(spec.FITS))
                ]
            )

        out[key] = {"total": summarize_group(cohort), "body": {k: summarize_group([k]) for k in cohort}}
    return out


if __name__ == "__main__":
    import json

    from . import common

    data = collect()
    path = spec.CACHE / "distribution.json"
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    runs = [common.load(i) for i in spec.FITS]
    arrays = {k: np.stack([r[k] for r in runs]) for k in runs[0]}
    for key, rows in summarize(data, arrays).items():
        for label, item in {"total": rows["total"], **rows.get("body", rows.get("by_kind", {}))}.items():
            print(f"{key:10s} {label:14s} {item['ratio']:6.2f} {item['cost_prior']:.6f} {item['cost_live']:.6f}")
