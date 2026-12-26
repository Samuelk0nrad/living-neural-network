"""Compare frozen controllers on the same public eight-second change_flight launches."""

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from lab.continual.loop import change_flight as change
from lab.continual.loop.screen_archive import _parse
from lab.continual.loop.tables import table

PANEL = dict(change.PROTOCOL, seed=2641000, batch=128, seconds=8, at=75, modes=list(change.MODES))
WIDTHS = (12, 38)
BOOT, BOOT_SEED = 4096, 2641099
METRICS = ("stable_2s", "stable_5s", "final_hold_pp")


def _load(source):
    if isinstance(source, Mapping):
        data = dict(source)
        count = len(source)
    else:
        with np.load(source, allow_pickle=False) as archive:
            data = dict(archive)
            count = len(archive.files)
    if count != len(data) or set(data) != {"panel", "ports", "lag", "trace"} or data["panel"].shape != ():
        raise ValueError("Unexpected change-flight arrays")
    meta = _parse(str(data["panel"]))
    change.validate(data)
    fixed = {k: v for k, v in meta.items() if k not in ("channels", "models", "weights", "pack", "torch", "device")}
    if (
        json.dumps(fixed, sort_keys=True) != json.dumps(PANEL, sort_keys=True)
        or not meta["torch"].strip()
        or any(type(w) is not int for w in meta["channels"])
    ):
        raise ValueError("Unexpected comparison protocol")
    return meta, data


def _join(archives, weights):
    if isinstance(archives, (Mapping, str, Path)):
        archives = [archives]
    hashes = {name: hashlib.sha256(Path(path).read_bytes()).hexdigest() for name, path in weights.items()}
    traces = {}
    pairing = None
    for source in archives:
        meta, data = _load(source)
        key = (meta["torch"], meta["device"], data["lag"].tobytes(), data["ports"].tobytes())
        if pairing is None:
            pairing = key
        if key != pairing:
            raise ValueError("Unpaired simulator, launch delays or ports")
        for name, digest, trace in zip(meta["models"], meta["weights"], data["trace"], strict=True):
            if hashes.get(name) != digest:
                raise ValueError(f"Unknown or mismatched checkpoint {name}")
            for width, branch in zip(meta["channels"], trace, strict=True):
                if (name, width) in traces:
                    raise ValueError(f"Repeated controller and width {name} {width}")
                traces[name, width] = branch
    if set(traces) != {(name, width) for name in weights for width in WIDTHS}:
        raise ValueError("Expected both widths for every checkpoint")
    return traces, hashes


def _score(y):
    hz, t = change.HZ, 2 * PANEL["at"]
    # Censor permanently at first contact, including contacts before the fork.
    live = ~np.maximum.accumulate(y == 2, axis=1)
    survived = live[:, t - 1]
    stable = (y[:, t:] == 1) & live[:, t:]
    final = stable[:, -hz:].all(1)
    values = np.stack((stable[:, : 2 * hz].sum(1) / hz, stable.sum(1) / hz, 100.0 * final))
    # Match the published prior-holder denominator and loss/regain rule exactly.
    counts, _ = change._row(y[survived], None, t)
    lost, regained = counts["prior_lost"], counts["prior_regained"]
    return {
        "launches": len(y),
        "pre_contact": int((~survived).sum()),
        "clear": int(live[:, -1].sum()),
        "stable_2s": float(values[0].mean()),
        "stable_5s": float(values[1].mean()),
        "final_hold": int(final.sum()),
        "prior_hold": counts["prior_hold"],
        "prior_lost": lost,
        "prior_regained": regained,
        "recovery": regained / lost if lost else None,
    }, values


def summary(archives, weights, *, reference="plain"):
    """Read paths or change_flight array mappings. Weights map full labels to checkpoint paths."""
    if reference not in weights:
        raise ValueError("Supply the named reference checkpoint")
    traces, hashes = _join(archives, weights)
    n = PANEL["batch"]
    # Reuse paired launch multiplicities for all widths, branches and checkpoints.
    draws = np.random.default_rng(BOOT_SEED).multinomial(n, np.full(n, 1 / n), size=BOOT) / n
    scores, contrasts = [], []
    for width in WIDTHS:
        for i, mode in enumerate(change.MODES):
            base, ref = _score(traces[reference, width][i])
            for name in weights:
                label = {"name": name, "channels": width, "mode": mode}
                if name == reference:
                    scores.append({**label, **base})
                    continue
                score, values = _score(traces[name, width][i])
                scores.append({**label, **score})
                delta = values - ref
                bounds = np.quantile(draws @ delta.T, [0.025, 0.975], axis=0)
                for j, metric in enumerate(METRICS):
                    label[metric] = [float(delta[j].mean()), *bounds[:, j].tolist()]
                contrasts.append(label)
    return {"reference": reference, "weights": hashes, "scores": scores, "contrasts": contrasts}


def results(report):
    """Render a summary as Markdown."""
    rows = []
    for r in report["scores"]:
        recovery = f"{r['prior_regained']}/{r['prior_lost']}" if r["prior_lost"] else "—"
        rows.append(
            (
                r["name"],
                r["channels"],
                r["mode"],
                r["pre_contact"],
                r["clear"],
                f"{r['stable_2s']:.3f}",
                f"{r['stable_5s']:.3f}",
                r["final_hold"],
                r["prior_hold"],
                recovery,
            )
        )

    def interval(x):
        return f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"

    pairs = [(r["name"], r["channels"], r["mode"], *(interval(r[k]) for k in METRICS)) for r in report["contrasts"]]
    return "\n\n".join(
        (
            (
                "All 128 starts count. Pre counts contacts before 3 s. Clear requires no contact through 8 s. "
                "Stable time stops at first contact. Final and prior require a full second of stability. "
                "Recovery counts prior holders who regained a hold among those who lost it."
            ),
            table("Controller|Sensors|Mode|Pre|Clear|Stable 2 s|Stable 5 s|Final|Prior|Regained/lost", rows),
            f"Controller minus {report['reference']}. Pointwise 95% paired launch intervals exclude retraining variation.",
            table("Controller|Sensors|Mode|Stable 2 s|Stable 5 s|Final (percentage points)", pairs),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--weight", action="append", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--reference", default="plain")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    pairs = [s.split("=", 1) for s in args.weight]
    if any(len(p) != 2 or not all(p) for p in pairs) or len(dict(pairs)) != len(pairs):
        parser.error("Use distinct NAME=CHECKPOINT entries")
    report = summary(args.archives, dict(pairs), reference=args.reference)
    print(json.dumps(report, allow_nan=False) if args.json else results(report))


if __name__ == "__main__":
    main()
