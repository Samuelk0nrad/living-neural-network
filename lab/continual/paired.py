"""Common pairing checks and aggregation for simulated lives and training seeds."""

from collections import defaultdict
from statistics import fmean


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def unique(pairs):
    """Build a trial index without silently discarding duplicate measurements."""
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate measurement for {key}")
        out[key] = value
    return out


def paired(pairs):
    """[(training seed, life seed, actual, alternative)] with one record per life."""
    if len({(i, s) for i, s, _, _ in pairs}) != len(pairs):
        raise ValueError("A paired life was counted more than once")
    by_seed = group(pairs, lambda x: x[0])
    diff = [actual - alternative for _, _, actual, alternative in pairs]
    return {
        "n": len(pairs),
        "difference": fmean(diff),
        "wins": sum(d > 0 for d in diff),
        "ties": sum(d == 0 for d in diff),
        "by_init": {str(init): fmean(a - b for _, _, a, b in rows) for init, rows in by_seed.items()},
    }


def returning(visits, key="early"):
    return fmean(v[key] for v in visits if v["no_gap"] is not None)


def contrast(values, reference):
    """Match paired rows by initialization and body seed, independent of file order."""
    if values.keys() != reference.keys():
        raise ValueError("Mismatched paired trials")
    return paired([(i, s, values[i, s], reference[i, s]) for i, s in sorted(values)])


def average_panels(panels):
    if not panels or any(panel.keys() != panels[0].keys() for panel in panels):
        raise ValueError("Mismatched panels")
    return {k: fmean(panel[k] for panel in panels) for k in sorted(panels[0])}
