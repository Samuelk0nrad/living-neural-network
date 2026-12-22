"""Paired decisions, controls and attribution tests declared before opening the new starts."""

from math import comb

import numpy as np

from .. import control_results, latency_results, transfer_results
from ..decisions import audit, audit_results
from . import evaluate, model

P = evaluate.PROTOCOL
PRIMARY = ("matched", "cross", "matched-cross")
ORIGINAL = audit.DRIVER
# Direct contrasts in addition to the comparison with the base training recipe.
OTHERS = {
    "ridge-window": ("ridge", "window"),
    "ridge-slope": ("ridge", "slope"),
    "window-slope": ("window", "slope"),
    "matched": ("ridge-window", "ridge-slope", "window-slope"),
    "cross": ("local",),
    "matched-local": ("matched", "local"),
    "matched-cross": ("matched-local", "matched", "cross"),
}
PROTECTED = ("tanks", "tanks_after", "wheel")
RECOVERY = {"stop-slope": "slope", "stop-matched": "matched", "stop-both": "stop-matched", "anchored": "matched"}


def resample(inits=P.INITS, seed=P.allocation[2]):
    return np.random.default_rng(seed).integers(len(inits), size=(20000, len(inits)))


def sign_test(wins, losses):
    """One-sided exact binomial tail on the non-tied training seeds."""
    n = wins + losses
    if wins < 0 or losses < 0:
        raise ValueError("Invalid sign counts")
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def holm(p):
    """Family-wise adjusted p-values, monotone in the raw p-values."""
    result = {}
    previous = 0
    for j, key in enumerate(sorted(p, key=p.get)):
        if not 0 <= p[key] <= 1:
            raise ValueError("Invalid probability")
        previous = min(1.0, max(previous, (len(p) - j) * p[key]))
        result[key] = previous
    return result


def estimate(change, draws):
    """Candidate minus reference, with the training fit as the sampling unit."""
    delta = np.asarray(change, dtype=float)
    if delta.shape != (draws.shape[1],) or not np.isfinite(delta).all():
        raise ValueError("Expected one finite difference per training seed")
    low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
    wins, losses = int((delta < 0).sum()), int((delta > 0).sum())
    return {
        "delta": float(delta.mean()),
        "low": float(low),
        "high": float(high),
        "lower": wins,
        "higher": losses,
        "p": sign_test(wins, losses),
        "diff": delta.tolist(),
    }


def reliable(row):
    return row["delta"] < 0 and row["high"] < 0 and row["lower"] >= 10


INTERACTION_CONTROLS = {"prior-cross": ("prior-local",), "fit-cross": ("fit-local",), "prior-pool": ("prior-local",)}
SELECTION_CONTROLS = {prefix + "select": (prefix + "self", prefix + "uniform") for prefix in model.POSITIONS}
PRIMARY_CONTROLS = {k: () if k == "matched" else OTHERS[k] for k in PRIMARY}


def criteria(contrasts, matches=PRIMARY_CONTROLS):
    adjusted = holm({k: contrasts[k, ORIGINAL]["p"] for k in matches})
    result = {}
    for k, against in matches.items():
        primary = contrasts[k, ORIGINAL]
        passed = reliable(primary) and adjusted[k] <= 0.05
        controls = {ref: reliable(contrasts[k, ref]) for ref in against}
        result[k] = {
            "holm": adjusted[k],
            "primary": passed,
            "controls": controls,
            "attributed": passed and all(controls.values()),
        }
    return result


def comparisons(p=P):
    for k in p.CASES:
        if k != ORIGINAL:
            yield k, ORIGINAL
        if p.study == "adaptation":
            for ref in OTHERS.get(k, ()):
                yield k, ref
    if p.study == "calibration":
        yield from RECOVERY.items()
        yield "stop-both", "matched"
    if p.study == "replication":
        yield "fit-cross", "fit-local"
    if p.study == "selection":
        for candidate, refs in SELECTION_CONTROLS.items():
            for ref in refs:
                yield candidate, ref
            yield refs[1], refs[0]
    if p.study == "sensors":
        yield "cross", "local"
        for k, refs in INTERACTION_CONTROLS.items():
            for ref in refs:
                yield k, ref
        for branch in ("prior", "fit"):
            for kind in ("cross", "local"):
                yield f"{branch}-{kind}", kind
        yield "prior-pool", "prior-cross"
        yield "prior-pool", "cross"


def family(contrasts, references):
    values = {k: contrasts[k, ref] for k, ref in references.items()}
    probabilities = holm({k: v["p"] for k, v in values.items()})
    return {
        k: {"reference": references[k], "holm": probabilities[k], "passed": reliable(row) and probabilities[k] <= 0.05}
        for k, row in values.items()
    }


def correction_checks(contrasts):
    return {
        "recovery": family(contrasts, RECOVERY),
        "replacement": family(contrasts, dict.fromkeys(RECOVERY, ORIGINAL)),
    }


def choice_checks(contrasts, p):
    if p.study == "calibration":
        return correction_checks(contrasts)
    if p.study == "sensors":
        return criteria(contrasts, INTERACTION_CONTROLS)
    if p.study == "replication":
        return criteria(contrasts, {"fit-cross": ("fit-local",)})
    if p.study == "selection":
        return criteria(contrasts, SELECTION_CONTROLS)
    return criteria(contrasts)


def factors():
    """Average each adaptation change across the four settings of the other two factors."""
    by_recipe = {model.CASES[k]: k for k in model.ADAPTATION}
    for key, off, on in (("ridge", 0.01, 0.001), ("window", False, True), ("slope", False, True)):
        yield key, [(by_recipe[r._replace(**{key: on})], k) for r, k in by_recipe.items() if getattr(r, key) == off]


def decisions(summary, draws, p=P):
    cfg, data = summary
    is_bridge = cfg["phase"] == "bridge"
    names = {k: k for k in p.CASES}
    copies = evaluate.diagnostic_copies(p)
    names.update({k: k for k in copies})
    if is_bridge:
        names[ORIGINAL] = evaluate.NEW_DRIVER
        names["old"] = audit.DRIVER
    flat = float(data["flat"].mean())
    result = {}
    for key, observer in names.items():
        stats = {k: audit_results.by_fit(summary, k, observer) for k in audit.SCORES}
        means = {k: float(v.mean()) for k, v in stats.items()}
        body = {k: audit_results.by_fit(summary, "menu_regret", observer, body=k) for k in cfg["bodies"]}
        timing = {
            k: float(audit_results.by_fit(summary, "menu_regret", observer, delay=k).mean()) for k in cfg["delays"]
        }
        result[key] = {
            "mean": means,
            "by_fit": stats["menu_regret"],
            "timing": timing,
            "body": body,
            "hit": audit_results.best_when_different(means["best_rate"], flat),
        }
    contrasts = {}
    pairs = list(comparisons(p))
    pairs.extend(copies.items())
    if is_bridge:
        pairs.extend((k, "old") for k in model.CASES)
    for k, ref in pairs:
        a, b = result[k], result[ref]
        delta = a["by_fit"] - b["by_fit"]
        row = estimate(delta, draws)
        differences = {m: a["body"][m] - b["body"][m] for m in cfg["bodies"]}
        row["body"] = {m: float(v.mean()) for m, v in differences.items()}
        row["omitting"] = {m: float(np.mean([v for j, v in differences.items() if j != m])) for m in cfg["bodies"]}
        contrasts[k, ref] = row
    effects = {
        name: estimate(np.mean([result[k]["by_fit"] - result[j]["by_fit"] for k, j in pairs], axis=0), draws)
        for name, pairs in (factors() if p.study == "adaptation" else ())
    }
    return {
        "scores": result,
        "contrasts": contrasts,
        "effects": effects,
        "tests": choice_checks(contrasts, p) if cfg["phase"] == "decisions" else {},
        "common": {k: float(data[k].mean()) for k in audit.COMMON},
        "menus": {
            b: {key: float(audit_results.by_fit(summary, key, body=b).mean()) for key in ("flat", "random_regret")}
            for b in cfg["bodies"]
        },
    }


def driving(rows, draws, p=P):
    values, failures = {}, {}
    for k in p.CASES:
        block, failures[k] = latency_results.measurements(rows, k, protocol=p)
        block.update(control_results.after_swap([rows[k, i] for i in p.INITS]))
        values[k] = block
    scores = {k: {name: float(v.mean()) for name, v in block.items()} for k, block in values.items()}
    contrasts, checks = {}, {}
    for k, ref in comparisons(p):
        contrasts[k, ref] = metrics = {
            name: transfer_results.paired(v, values[ref][name], draws, inits=p.INITS) for name, v in values[k].items()
        }
        checks[k, ref] = latency_results.adoption(
            {"original": metrics}, {"original": failures[ref], k: failures[k]}, k, PROTECTED
        )
    effects = {
        key: {
            metric: estimate(
                np.mean([(values[a][metric] - values[b][metric]).mean(axis=1) for a, b in pairs], axis=0), draws
            )
            for metric in ("main", "delayed", "both")
        }
        for key, pairs in (factors() if p.study == "adaptation" else ())
    }
    return {"scores": scores, "failures": failures, "checks": checks, "contrasts": contrasts, "effects": effects}


def summarize(raw, rows, observations, p=P):
    draws = resample(p.INITS, p.allocation[2])
    full = driving(rows, draws, p)
    fresh = decisions(observations["decisions"], draws, p)
    bridge = decisions(observations["bridge"], draws, p) if "bridge" in observations else None
    qualifies = []
    tests = fresh["tests"]
    if p.study == "calibration":
        votes = {k: v["passed"] for k, v in tests["replacement"].items()}
    else:
        votes = {k: v["attributed"] for k, v in tests.items()}
    for k, passed in votes.items():
        if (
            passed
            and max(fresh["contrasts"][k, ORIGINAL]["omitting"].values()) < 0
            and full["checks"][k, ORIGINAL]["promote"]
        ):
            qualifies.append(k)
    timing = {}
    for k in p.CASES:
        fits = [r for r in raw["training"] if r["role"] == k]
        timing[k] = {
            "setup": float(np.median([r["time"]["setup_s"] for r in fits])),
            "train": float(np.median([r["time"]["train_s"] for r in fits])),
            "bytes": max(r["time"]["peak_bytes"] for r in fits),
            "loss": float(np.mean([r["losses"][-1] for r in fits])),
        }
    summary = {"driving": full, "fresh": fresh, "bridge": bridge, "timing": timing, "qualified": qualifies}
    if "transfer" in observations:
        summary["transfer"] = decisions(observations["transfer"], draws, p)
    return summary
