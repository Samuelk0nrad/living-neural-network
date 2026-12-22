"""Does a controller selectively keep useful corrections? Recalculate offline from published decisions."""

import argparse

import numpy as np

from . import archive, choices, replication, scoring

SOURCE = archive.DATA / "selectivity.json.gz"
GROUPS = {"main": choices.MAIN, "transfer": choices.EXTRA}
TAGS = {"first": "", "repeat": "repeat-"}


def decompose(payoffs, prior, live, actions):
    """Split one fit into blocks of exchangeable starts, with one or more action assignments."""
    if (
        prior.ndim != 2
        or prior.shape != live.shape
        or payoffs.ndim != 3
        or payoffs.shape[:2] != prior.shape
        or actions.ndim != 3
        or actions.shape[1:] != prior.shape
        or not len(actions)
    ):
        raise ValueError("Invalid decision blocks")
    for x in (prior, live, actions):
        if x.dtype.kind not in "iu" or np.any((x < 0) | (x >= payoffs.shape[-1])):
            raise ValueError("Invalid choice")
    i, j = np.indices(prior.shape)
    y = payoffs[i, j, actions]
    original = payoffs[i, j, live]
    gain = original - payoffs[i, j, prior]
    best = payoffs.max(-1)
    if not all(np.isfinite(x).all() for x in (y, gain, best)):
        raise ValueError("Missing or unavailable choice")
    delta = y - original
    third = (actions != prior) & (actions != live)
    # Keep all third actions at their observed positions. Among disagreements
    # using one of the proposed winners, count the mass switching back to Prior.
    endpoints = ((prior != live) & ~third).mean(0)
    back = ((prior != live) & (actions == prior)).mean(0)
    third_gain = (delta * third).mean(0)
    if not np.allclose(delta.mean(0), third_gain - back * gain, atol=1e-14, rtol=0):
        raise ValueError("Endpoint and third-action changes do not reconcile")
    useful, harmful = np.maximum(gain, 0), np.maximum(-gain, 0)
    opportunity = float((endpoints * useful).sum())
    risk = float((endpoints * harmful).sum())
    kept = float(1 - (back * useful).sum() / opportunity) if opportunity else None
    avoided = float((back * harmful).sum() / risk) if risk else None
    n = endpoints.sum(axis=1, keepdims=True)
    matched = np.divide(back.sum(1, keepdims=True), n, out=np.zeros_like(n), where=n > 0)
    blanket = float(back.sum() / n.sum()) if n.sum() else 0.0
    row = {
        "n": int(prior.size),
        "same": int((prior == live).sum()),
        "prior_cost": float((best - payoffs[i, j, prior]).mean()),
        "live_cost": float((best - original).mean()),
        "cost": float((best - y).mean()),
        "gain": float(delta.mean()),
        "third": float(third.sum() / len(actions)),
        "third_gain": float(third_gain.mean()),
        "endpoint_gain": float((-back * gain).mean()),
        "revert": blanket,
        "opportunity": opportunity,
        "risk": risk,
        "kept": kept,
        "avoided": avoided,
        "selectivity": kept + avoided - 1 if opportunity and risk else None,
        "vs_blanket": float(((blanket * endpoints - back) * gain).mean()),
        "vs_matched": float(((matched * endpoints - back) * gain).mean()),
    }
    for name, mask in (("useful", gain > 0), ("harmful", gain < 0), ("tie", gain == 0)):
        row[name] = int(mask.sum())
        row[name + "_gain"] = float((mask * delta).mean())
        row[name + "_third"] = float((mask * third_gain).mean())
    return row


def _blocks(values, bodies):
    """Separate bodies, delays and checkpoints before matching the eight starts."""
    shape = choices.SHAPE
    selected = [choices.BODIES.index(b) for b in bodies]
    grid = values.reshape(*shape, *values.shape[1:])[selected]
    return grid.swapaxes(2, 3).reshape(-1, shape[2], *values.shape[1:])


def verify_costs(groups, published, rank):
    for name, cases in groups.items():
        table = published[name]
        for case, rows in cases.items():
            ref = table[rank if case in ("rank", "shuffled") else case]
            costs = np.asarray([r["cost"] for r in rows])
            if case == "shuffled":
                np.testing.assert_allclose(costs.mean(), ref["shuffle"], rtol=0, atol=1e-12)
            else:
                np.testing.assert_allclose(costs, ref["by_fit"], rtol=0, atol=1e-12)
                if sum(r["third"] for r in rows) != ref["third"]:
                    raise ValueError("Third-action count differs from the original study")
            for key, baseline in (("prior_cost", "prior"), ("live_cost", "original")):
                np.testing.assert_allclose([r[key] for r in rows], table[baseline]["by_fit"], rtol=0, atol=1e-12)


def study(tag):
    tapes, weights, info, _ = archive.inputs(tag)
    protocol = replication.P if tag else archive.PRIMARY
    rank = "rank" if tag else "relative-regret"
    extra = ("menu",) if tag else ("switch-value", "sequence-value")
    groups = {k: {m: [] for m in ("rank", "shuffled", *extra)} for k in GROUPS}
    for pos, init in enumerate(protocol.INITS):
        h, m, y = (tapes[k][pos] for k in ("history", "menu", "rewards"))
        prior, live = (scoring.choose(m, v) for v in scoring.endpoints(m))
        if not np.array_equal(live, tapes["live"][pos]):
            raise ValueError("Live decision mismatch")
        cls = replication.Rank if tag else scoring.Rule
        indices = choices.score(cls(rank, weights[init, rank]), h, m)
        policies = {"rank": indices[:1], "shuffled": indices}
        for case in extra:
            policies[case] = cls(case, weights[init, case]).index(h, m)[None]
        # Only after the choices are committed, look up the hidden payoffs.
        for name, bodies in GROUPS.items():
            args = [_blocks(v, bodies) for v in (np.where(m[..., 0], y, -np.inf), prior, live)]
            for case, actions in policies.items():
                assignments = np.stack([_blocks(row, bodies) for row in actions])
                groups[name][case].append(decompose(*args, assignments))
    path = archive.DATA / (tag + "results.json.gz")
    if path.exists():
        verify_costs(groups, archive.read_json(path)["decisions"], rank)
    return {
        "fits": list(protocol.INITS),
        "resampling": protocol.allocation[2],
        "groups": groups,
        "decisions": info["decisions"],
        "weights": info["weights"],
    }


def interval(rows, field, draws, reference=None):
    values = np.asarray([r[field] for r in rows], dtype=float)
    if reference is not None:
        values -= np.asarray([r[field] for r in reference], dtype=float)
    if not np.isfinite(values).all():
        return None
    q = np.quantile(values[draws].mean(1), [0.025, 0.975])
    return [float(values.mean()), *q.tolist()]


def verify(saved, doc):
    """Allow last-bit reduction differences, never a changed source, count or denominator."""
    if isinstance(doc, dict):
        if doc.keys() != saved.keys():
            raise ValueError("Changed fields")
        for k, v in doc.items():
            verify(saved[k], v)
    elif isinstance(doc, list):
        for a, b in zip(saved, doc, strict=True):
            verify(a, b)
    elif isinstance(doc, float) and isinstance(saved, float):
        if not abs(saved - doc) < 1e-12:
            raise ValueError("Changed selectivity measurement")
    elif saved != doc:
        raise ValueError("Different source, count or denominator")


def main(check):
    doc = {name: study(tag) for name, tag in TAGS.items()}
    if not check:
        archive.save_json(SOURCE, doc)
    verify(archive.read_json(SOURCE), doc)
    print("Gains in thousandths per decision. Intervals use paired fit resampling.")
    for cohort, data in doc.items():
        draws = replication.DRAWS if cohort == "repeat" else choices.DRAWS

        def display(rows, field, reference=None, *, draws=draws):
            estimate = interval(rows, field, draws, reference)
            if estimate is None:
                return "undefined"
            x, low, high = 1000 * np.asarray(estimate)
            return f"{x:+.3f} [{low:+.3f}, {high:+.3f}]"

        for group, cases in data["groups"].items():
            print(cohort, group)
            for method, rows in cases.items():
                print(f"  {method:15s} vs Live {display(rows, 'gain')}  vs matched {display(rows, 'vs_matched')}")
            for ref in ("shuffled", "menu"):
                if ref in cases:
                    print(f"  rank vs {ref:9s} {display(cases['rank'], 'gain', cases[ref])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Recompute and check the published per-fit archive")
    main(parser.parse_args().check)
