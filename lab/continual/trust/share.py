"""Follow-up only. Tune a two-forecast fixed-share rule, then replay held-out choices offline."""

import argparse
import hashlib
from dataclasses import dataclass
from itertools import product

import numpy as np

from ..adaptation import results
from ..decisions import audit
from . import analysis, archive, choices, fit, generate, notes, scoring, spec

GRID = tuple(product((0.5, 2, 8, 32, 128), (1 / 64, 1 / 16, 1 / 4)))
BASELINES = ("original", "prior", "fixed", "recent")
GROUPS = {
    "Main": choices.MAIN,
    "Main without arm": tuple(b for b in choices.MAIN if b != "arm"),
    "Transfer": choices.EXTRA,
}
CACHE = spec.CACHE / "share" / "tuning.json.gz"
SOURCE = choices.DATA / "share.json.gz"
PAGE = spec.FOLDER / "share.md"
MARKER = "## Results on frozen histories"


@dataclass(frozen=True)
class Share:
    eta: float
    alpha: float
    case = "share"

    def __post_init__(self):
        if (self.eta, self.alpha) not in GRID:
            raise ValueError("Unexpected fixed-share settings")

    def weight(self, history):
        """Corrected weight from reported rewards and the two forecasts saved before each action."""
        h = np.asarray(history, dtype=np.float64)
        if h.ndim != 3 or h.shape[1:] != (spec.PAST, len(spec.FIELDS)) or not np.isin(h[..., 0], (0, 1)).all():
            raise ValueError("Wrong history shape or validity mask")
        w = np.full(len(h), 0.5)
        for record in h.transpose(1, 0, 2):
            valid = record[:, 0] == 1
            r, p, q = np.clip(record[:, 1:4], -1, 1).T
            prior = (1 - w) * np.exp(-self.eta * ((p - r) / 2) ** 2)
            live = w * np.exp(-self.eta * ((q - r) / 2) ** 2)
            posterior = live / (prior + live)
            w = np.where(valid, self.alpha + (1 - 2 * self.alpha) * posterior, w)
        if not np.isfinite(w).all():
            raise ValueError("Nonfinite forecast history")
        return w

    def index(self, history, menu):
        w = self.weight(history)[:, None]
        p, q = scoring.endpoints(menu)
        return scoring.choose(menu, (1 - w) * p + w * q)


def grid_costs(history, menu, rewards):
    """Tune on the same generated two-step objective as the constant control."""
    offered = menu[..., 0] == 1
    if not offered.any(axis=1).all():
        raise ValueError("Invalid generated menu")
    best = np.where(offered, rewards, -np.inf).max(axis=1)
    rows = np.arange(len(best))
    return [float((best - rewards[rows, Share(*config).index(history, menu)]).mean()) for config in GRID]


def select(costs):
    values = np.asarray(costs)
    if values.shape != (len(GRID),) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid tuning costs")
    return list(GRID[np.argmin(values)])


def streams(training):
    return archive.keyed(
        [r for r in training["streams"] if r["settings"]["split"] == "tune"],
        ("sha256",),
        ((r["data"],) for r in training["post"] if r["case"] == "fixed"),
    )


def sources(training):
    by_fit = archive.keyed([r for r in training["post"] if r["case"] == "fixed"], ("init",), product(spec.FITS))
    by_hash = streams(training)
    for init in spec.FITS:
        fixed = by_fit[init,]
        split = by_hash[fixed["data"],]
        s = split["settings"]
        if (s["init"], s["model"], s["stream"], split["rows"]) != (init, fixed["base"], 10015, 16384):
            raise ValueError("Wrong tuning split or original model")
        yield {"init": init, "base": fixed["base"], "tune": fixed["data"], "rows": split["rows"]}


def tune(training):
    """All twelve choices are fixed here. This function never opens the decision archive."""
    rows = []
    for source in sources(training):
        args, meta = fit.load_data(source["init"], "tune", source["base"])
        if (meta["sha256"], len(args[0])) != (source["tune"], source["rows"]):
            raise ValueError("Different generated tuning data")
        scores = grid_costs(*args)
        rows.append({**source, "costs": scores, "selected": select(scores)})
        print(source["init"], rows[-1]["selected"], min(scores), flush=True)
    return {"grid": [list(x) for x in GRID], "fits": rows}


def frozen(tuning, training):
    if tuning["grid"] != [list(x) for x in GRID]:
        raise ValueError("Different fixed-share grid")
    selected = {}
    for row, source in zip(tuning["fits"], sources(training), strict=True):
        if any(row[k] != v for k, v in source.items()) or row["selected"] != select(row["costs"]):
            raise ValueError("Changed tuning data or selected configuration")
        selected[row["init"]] = Share(*row["selected"])
    return selected


def replay(data, fixed, rule):
    """Use exactly the eight cyclic shifts in the original protocol, after fitting."""
    rules = {case: scoring.Rule(case, fixed if case == "fixed" else {}) for case in BASELINES}
    projections = choices.projections(data, {**rules, "share": rule}, include_cross=False)
    indices = {k: row["index"] for k, row in projections.items()}
    outcomes = {k: row["cost"] for k, row in projections.items()}
    for key in ("share", "recent"):
        outcomes[f"{key}-shuffle"] = projections[key]["shuffle"]
    outcomes["weight"] = rule.weight(data["history"])
    outcomes["third"] = (indices["share"] != indices["prior"]) & (indices["share"] != indices["original"])
    # Compact sufficient statistics for each fit, body, and motor delay.
    cells = {key: value.reshape(choices.SHAPE).mean(axis=(2, 3)).tolist() for key, value in outcomes.items()}
    return {"indices": generate.digest(indices), "cells": cells}


def evaluate(tuning):
    training = archive.read_json(archive.paths()["training"])
    selected = frozen(tuning, training)
    tapes, weights, records, _ = archive.inputs()
    if training["decisions"] != records["decisions"] or training["weights"] != records["weights"]:
        raise ValueError("Decision inputs changed between tuning and replay")
    rows = []
    for pos, init in enumerate(spec.FITS):
        sample = {key: value[pos] for key, value in tapes.items()}
        result = replay(sample, weights[init, "fixed"], selected[init])
        rows.append({"init": init, **result})
    return {
        "tuning": tuning,
        "decisions": training["decisions"],
        "weights": training["weights"],
        "bodies": list(choices.BODIES),
        "delays": list(audit.DELAYS),
        "fits": rows,
    }


def mean_by_fit(rows, bodies, delay=None):
    labels = [choices.BODIES.index(b) for b in bodies]
    steps = slice(None) if delay is None else [audit.DELAYS.index(delay)]

    def reduce(key):
        x = np.array([row["cells"][key] for row in rows])[:, labels][:, :, steps]
        return x.mean(axis=(1, 2))

    return {key: reduce(key) for key in rows[0]["cells"]}


KEYS = (*BASELINES, "recent-shuffle", "share", "share-shuffle")
LABELS = ("Original", "Prior", "Fixed", "Recent", "Recent shuffled", "Share", "Share shuffled")


def row(label, values):
    return [label, *(notes.n(values[k].mean()) for k in KEYS), f"{values['weight'].mean():.1%}"]


def contrast_table(rows):
    contrasts = []
    for label, group in GROUPS.items():
        values = mean_by_fit(rows, group)
        for key in (*BASELINES, "share-shuffle"):
            stat = results.estimate(values["share"] - values[key], choices.DRAWS)
            name = LABELS[KEYS.index(key)]
            contrasts.append([label, name, notes.d(stat["delta"]), notes.bound(stat), stat["lower"], stat["higher"]])
    return notes.table(["Group", "Compared with", "Δ cost", "95% interval", "Lower", "Higher"], contrasts, left=2)


def tables(data):
    rows = data["fits"]
    groups, bodies, fits = [], [], []
    main = mean_by_fit(rows, choices.MAIN)
    for label, group in GROUPS.items():
        for delay in (None, *audit.DELAYS):
            values = mean_by_fit(rows, group, delay)
            groups.append(row(label + (" · both" if delay is None else f" · {delay} ms"), values))
    for body in choices.BODIES:
        bodies.append(row(body, mean_by_fit(rows, [body])))
    for j, entry in enumerate(data["tuning"]["fits"]):
        eta, alpha = entry["selected"]
        fits.append(
            [
                entry["init"],
                eta,
                f"1/{round(1 / alpha)}",
                notes.n(min(entry["costs"])),
                *(notes.n(main[k][j]) for k in KEYS),
            ]
        )
    return notes.page(
        MARKER,
        (
            "Lower cost means less missed reward. Each group uses the same Original-driven histories for all "
            "columns. The last column is Share’s mean weight on the corrected forecast. A weight is a fraction "
            "in the blend. It does not estimate the probability of choosing a better command."
        ),
        notes.table(["Group and delay", *LABELS, "Correction weight"], groups),
        "### Paired differences across training seeds",
        (
            "Subtract the named reference from Share on each fit. Negative favors Share. The last two columns "
            "count fits with lower and higher cost. Intervals use the paired fits, pooled over both delays. "
            "These exploratory comparisons have no multiplicity correction."
        ),
        contrast_table(rows),
        "### Both delays by body",
        (
            "Each body contributes 1,536 decisions. The first seven are the main group. The remaining four "
            "test transfer. The 10,752 main choices and 6,144 transfer choices include every checkpoint."
        ),
        notes.table(["Body", *LABELS, "Correction weight"], bodies),
        "### Synthetic settings and held-out costs by fit",
        (
            "Tune gives the lowest cost on the separate synthetic split. The following columns use the seven "
            "main bodies under both timings. The compressed data retain all fifteen tuning costs and every "
            "fit’s breakdown by body and delay."
        ),
        notes.table(["Fit", "η", "α", "Tune", *LABELS], fits),
        f"Tuning record SHA-256 is `{hashlib.sha256(archive.encode(data['tuning'])).hexdigest()}`.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune", action="store_true", help="Fit on generated tuning splits without opening test data")
    mode.add_argument("--publish", action="store_true", help="Use the twelve frozen configurations to score the menus")
    mode.add_argument("--check", action="store_true", help="Verify saved tuning choices and recompute held-out results")
    mode.add_argument(
        "--check-tuning", action="store_true", help="Recompute all costs from the optional generated splits"
    )
    args = parser.parse_args()
    if args.tune or args.check_tuning:
        tuning = tune(archive.read_json(archive.paths()["training"]))
        if args.tune:
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            archive.save_json(CACHE, tuning)
        else:
            analysis.verify(archive.read_json(SOURCE)["tuning"], tuning)
            print("Verified 180 synthetic tuning costs")
        return
    page = PAGE.read_text()
    prefix, _, _ = page.partition(MARKER)
    if args.publish:
        data = evaluate(archive.read_json(CACHE))
        archive.save_json(SOURCE, data)
        PAGE.write_text(prefix.rstrip() + "\n\n" + tables(data))
    else:
        saved = archive.read_json(SOURCE)
        data = evaluate(saved["tuning"])
        analysis.verify(saved, data)
        if page != prefix.rstrip() + "\n\n" + tables(data):
            raise ValueError("Fixed-share results page changed")
        print(
            f"Verified {len(data['fits'])} frozen choices and {len(data['fits']) * np.prod(choices.SHAPE):,} decisions"
        )


if __name__ == "__main__":
    main()
